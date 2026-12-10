"""Metal kernels for the block selector."""
import torch

METAL = r"""
#include <metal_stdlib>
using namespace metal;

kernel void pool_pivots(device float* h [[buffer(0)]],
                        const device int* pool [[buffer(1)]],
                        device int* output [[buffer(2)]],
                        const device int* sizes [[buffer(3)]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint n = uint(sizes[0]), count = uint(sizes[1]);
    threadgroup float best[256];
    threadgroup uint ids[256];
    threadgroup uint used[256];
    threadgroup float column[256];
    threadgroup uint pivot;
    threadgroup float denominator;
    used[tid] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step=0; step<count; ++step) {
        best[tid] = tid<n && !used[tid] ? h[tid*n+tid] : -INFINITY;
        ids[tid] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride=128; stride>0; stride/=2) {
            if (tid<stride) {
                uint a=ids[tid], b=ids[tid+stride];
                bool tie = best[tid+stride]==best[tid];
                bool earlier = b<n && (a>=n || pool[b]<pool[a]);
                if (best[tid+stride]>best[tid] || (tie && earlier)) {
                    best[tid]=best[tid+stride]; ids[tid]=b;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid==0) {
            pivot=ids[0]; used[pivot]=1;
            denominator=1.0f+max(h[pivot*n+pivot],0.0f);
            output[step]=pool[pivot];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid<n) column[tid]=h[tid*n+pivot];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ij=tid; ij<n*n; ij+=256) {
            uint i=ij/n, j=ij%n;
            h[ij]-=column[i]*column[j]/denominator;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

kernel void chol_spd(const device float* a [[buffer(0)]],
                    device float* l [[buffer(1)]],
                    device int* status [[buffer(2)]],
                    const device int* size [[buffer(3)]],
                    uint tid [[thread_index_in_threadgroup]]) {
    const uint n=uint(size[0]);
    threadgroup float diagonal;
    for(uint i=tid;i<n*n;i+=256) l[i]=0.0f;
    if(tid==0) status[0]=0;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for(uint j=0;j<n;++j) {
        if(tid==0) {
            float value=a[j*n+j];
            for(uint k=0;k<j;++k) value-=l[j*n+k]*l[j*n+k];
            if(!isfinite(value) || value<=0.0f) status[0]=1;
            diagonal=sqrt(max(value,1.0e-12f));
            l[j*n+j]=diagonal;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for(uint i=j+1+tid;i<n;i+=256) {
            float value=a[i*n+j];
            for(uint k=0;k<j;++k) value-=l[i*n+k]*l[j*n+k];
            l[i*n+j]=value/diagonal;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}
"""


class Kernels:
    def __init__(self):
        self.library = torch.mps.compile_shader(METAL)
        self.parameters = {}

    def params(self, values):
        key = tuple(values)
        if key not in self.parameters:
            self.parameters[key] = torch.tensor(values, dtype=torch.int32, device="mps")
        return self.parameters[key]

    def pivots(self, matrix, pool, count):
        if matrix.shape[0] > 256 or count > matrix.shape[0]:
            raise RuntimeError("Invalid fused pivot pool")
        output = torch.empty(count, dtype=torch.int32, device="mps")
        self.library.pool_pivots(matrix.contiguous(), pool.to(torch.int32).contiguous(),
            output, self.params([matrix.shape[0], count]), threads=[256, 1, 1], group_size=[256, 1, 1])
        return output.long()

    def cholesky(self, matrix):
        n = matrix.shape[0]
        if n > 512 or matrix.shape != (n, n):
            raise RuntimeError("Cholesky kernel supports square SPD matrices up to 512")
        factor = torch.empty_like(matrix)
        status = torch.empty(1, dtype=torch.int32, device="mps")
        self.library.chol_spd(matrix.contiguous(), factor, status, self.params([n]),
                             threads=[256, 1, 1], group_size=[256, 1, 1])
        return factor, status


