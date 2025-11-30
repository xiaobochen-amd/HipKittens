import torch
import my_kernel

def main():
    print("Testing my_gemm module...")
    print()
    
    # Create test tensors
    M, N, K = 256, 256, 64
    
    A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
    B = torch.randn(K, N, dtype=torch.bfloat16, device='cuda')
    C = torch.zeros(M, N, dtype=torch.bfloat16, device='cuda')
    
    print(f"Created tensors:")
    print(f"  A: shape={list(A.shape)}, dtype={A.dtype}, device={A.device}")
    print(f"  B: shape={list(B.shape)}, dtype={B.dtype}, device={B.device}")
    print(f"  C: shape={list(C.shape)}, dtype={C.dtype}, device={C.device}")
    print()
    
    # Call the C++ function
    print("Calling my_gemm.hgemm(A, B, C)...")
    print()
    my_kernel.hgemm(A, B, C, trans_a=False, trans_b=False)
    
    print()
    print("Done!")

if __name__ == "__main__":
    main()

