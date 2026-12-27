"""
Flash Attention in CUDA from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - vector_add
__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    // TODO: implement elementwise c[i] = a[i] + b[i]
    int idx = blockIdx.x*blockDim.x + threadIdx.x;

    if(idx<n){
        c[idx] = a[idx] + b[idx];
    }

}

# Step 2 - scale_array
__global__ void scale_array(float* a, float scalar, int n) {
    // TODO: multiply each element of a by scalar in place
    int idx = blockIdx.x*blockDim.x + threadIdx.x;

    if(idx<n){
        a[idx] = a[idx] * scalar;
    }
}

# Step 3 - elementwise_exp
__global__ void elementwise_exp(float* a, int n) {
    // TODO: replace each a[i] with expf(a[i])
    int idx = blockDim.x*blockIdx.x + threadIdx.x;
    if(idx<n){
        a[idx] = expf(a[idx]);
    }
}

# Step 4 - row_max
__global__ void row_max(const float* matrix, float* out, int rows, int cols) {
    // TODO: compute the max of each row and write it to out[r].
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    
    if(r<rows){

        float maxVal = matrix[r*cols];

        for(int i = 1; i<cols; i++){
            float val = matrix[r*cols + i];
            if(val>maxVal) maxVal = val;
        }

        out[r] = maxVal;
    }
}

# Step 5 - row_sum
__global__ void row_sum(const float* matrix, float* out, int rows, int cols) {
    // TODO: write out[r] = sum of matrix row r
    int r = blockDim.x*blockIdx.x + threadIdx.x;

    if(r<rows){
        float sum = matrix[r*cols];
        for(int i = 1; i<cols; i++){
            sum += matrix[r*cols + i];
        }
        out[r] = sum;
    }
}

# Step 6 - dot_product
__device__ float dot_product(const float* a, const float* b, int n) {
    // TODO: return the dot product of a and b
    

    float sum = 0.0;

    for(int i = 0; i<n; i++){
        sum+=a[i]*b[i];
    }
    return sum;
}

# Step 7 - matmul
__global__ void matmul(const float* a, const float* b,
                       float* c, int m, int k, int n) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {

        float sum = 0.0f;

        for (int i = 0; i < k; i++) {
            sum += a[row * k + i] * b[i * n + col];
        }

        c[row * n + col] = sum;
    }
}

# Step 8 - transpose
__global__ void transpose(const float* in, float* out, int rows, int cols) {
    // TODO: write out[c*rows + r] = in[r*cols + c]
    int c = blockDim.x*blockIdx.x + threadIdx.x;
    int r = blockDim.y*blockIdx.y + threadIdx.y;

    if(r<rows&&c<cols){
        out[c*rows + r] = in[r*cols + c];
        
    }
}

# Step 9 - qk_scores
__global__ void qk_scores(const float* q, const float* k, float* scores, int seq_len, int head_dim) {
    // TODO: compute scores[i, j] = dot(q_row_i, k_row_j) / sqrt(head_dim)
    int c = blockDim.x*blockIdx.x + threadIdx.x;
    int r = blockDim.y*blockIdx.y + threadIdx.y;
    //float* out;
    //transpose(k, out, seq_len, head_dim);
    if(r<seq_len && c<seq_len){
        scores[r*seq_len + c] = dot_product(q+r*head_dim,k+c*head_dim,head_dim)/sqrtf(head_dim);
    }

}

# Step 10 - softmax_rows
__global__ void softmax_rows(float* matrix, int rows, int cols) {
    // TODO: implement numerically stable row-wise softmax in place
    int r = blockDim.x*blockIdx.x + threadIdx.x;
    
    if(r<rows && cols>0){
        float maxVal = matrix[r*cols];
        for(int i = 1; i<cols; i++){
            if(maxVal<matrix[r*cols+i]){
                maxVal = matrix[r*cols+i];
            }
        }
        

        float sum = 0.0;

        for(int i = 0; i<cols; i++){
            matrix[r*cols+i] = expf(matrix[r*cols+i] - maxVal);
            sum += matrix[r*cols+i];
        }

        for(int i = 0; i<cols; i++){
            matrix[r*cols+i] /=sum; 

        }
    }
}

# Step 11 - pv_matmul
__global__ void pv_matmul(const float* p, const float* v, float* out, int seq_len, int head_dim) {
    // TODO: compute out[i, d] = sum_j p[i, j] * v[j, d]
    int c = blockDim.x*blockIdx.x + threadIdx.x;
    int r = blockDim.y*blockIdx.y + threadIdx.y;

    if(r<seq_len && c<head_dim){
        float sum = 0.0;
        for(int i = 0; i<seq_len; i++){
            sum += p[r*seq_len+i]*v[i*head_dim+c]; 
        }
        out[r*head_dim+c] = sum;
    }
}

# Step 12 - naive_attention
void naive_attention(
    const float* d_q,
    const float* d_k,
    const float* d_v,
    float* d_out,
    int seq_len,
    int head_dim
) {
    // Allocate intermediate scores matrix
    float* d_scores;

    cudaMalloc(
        &d_scores,
        seq_len * seq_len * sizeof(float)
    );

    // Configure 2D CUDA blocks
    dim3 block(8, 8);

    // Stage 1: QK scores
    dim3 grid_qk(
        (seq_len + 7) / 8,
        (seq_len + 7) / 8
    );

    qk_scores<<<grid_qk, block>>>(
        d_q, d_k, d_scores, seq_len, head_dim
    );

    // Stage 2: Row-wise softmax
    int threads = 128;
    int blocks = (seq_len + threads - 1) / threads;

    softmax_rows<<<blocks, threads>>>(
        d_scores, seq_len, seq_len
    );

    // Stage 3: PV matrix multiplication
    dim3 grid_pv(
        (head_dim + 7) / 8,
        (seq_len + 7) / 8
    );

    pv_matmul<<<grid_pv, block>>>(
        d_scores, d_v, d_out, seq_len, head_dim
    );

    cudaFree(d_scores);
}

# Step 13 - online_max
__device__ float online_max(float old_max, float new_val) {

    // Case 1: Both are NaN
    if (isnan(old_max) && isnan(new_val)) {
        return NAN;
    }

    // Case 2: Only old_max is NaN
    if (isnan(old_max)) {
        return new_val;
    }

    // Case 3: Only new_val is NaN
    if (isnan(new_val)) {
        return old_max;
    }

    // Case 4: Both are valid numbers or infinities
    if (new_val > old_max) {
        return new_val;
    }

    if (old_max > new_val) {
        return old_max;
    }

    // Case 5: Equal values, including signed zero
    if (old_max == 0.0f && new_val == 0.0f) {
        return 0.0f;
    }

    return old_max;
}

# Step 14 - correction_factor
__device__ float correction_factor(float old_max, float new_max) {
    // TODO: return the scalar used to rescale running statistics
    
    return expf(old_max - new_max);
}

# Step 15 - update_running_sum
__device__ float update_running_sum(float old_sum, float correction, float block_sum) {
    // TODO: combine the rescaled old sum with the new block sum
    return old_sum*correction+block_sum;
}

# Step 16 - rescale_output
__device__ void rescale_output(float* out_row, int head_dim, float correction) {
    // TODO: multiply each of the head_dim entries of out_row by correction in place
    for(int i = 0; i<head_dim; i++){
        out_row[i] *= correction;
    }
}

# Step 17 - load_tile
__device__ void load_tile(
    const float* src,
    float* shared_dst,
    int src_row_start,
    int src_col_start,
    int src_rows,
    int src_cols,
    int tile_rows,
    int tile_cols,
    int thread_id,
    int num_threads
) {
    int total_elements = tile_rows * tile_cols;

    for (int idx = thread_id;
         idx < total_elements;
         idx += num_threads) {

        // Convert linear index into tile coordinates
        int i = idx / tile_cols;
        int j = idx % tile_cols;

        // Calculate source coordinates
        int src_r = src_row_start + i;
        int src_c = src_col_start + j;

        // Copy if valid, otherwise zero-fill
        if (src_r >= 0 && src_r < src_rows &&
            src_c >= 0 && src_c < src_cols) {

            shared_dst[idx] = src[src_r * src_cols + src_c];

        } else {

            shared_dst[idx] = 0.0f;
        }
    }
}

# Step 18 - tile_scores (not yet solved)
# TODO: implement

# Step 19 - tile_rowmax (not yet solved)
# TODO: implement

# Step 20 - tile_exp (not yet solved)
# TODO: implement

# Step 21 - tile_rowsum (not yet solved)
# TODO: implement

# Step 22 - accumulate_pv (not yet solved)
# TODO: implement

# Step 23 - flash_attention_kernel (not yet solved)
# TODO: implement

# Step 24 - flash_attention_launcher (not yet solved)
# TODO: implement

# Step 25 - causal_mask (not yet solved)
# TODO: implement

# Step 26 - flash_attention_causal_kernel (not yet solved)
# TODO: implement

