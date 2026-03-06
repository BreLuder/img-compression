import numpy as np
from scipy.linalg import svd

#Gray Images Compression-----------------------

def gray_image_compression(img, k):
  U, S, Vt = svd(img, full_matrices = False)        #Compute the SVD and select only k

  return  U[:,:k], S[:k], Vt[:k,:]

def gray_image_reconstruction(U_k, S_k, Vt_k):
  truncated_img = U_k @ np.diag(S_k) @ Vt_k  #Computation of the truncated matrix.  
  reconstructed_img = np.clip(truncated_img, 0, 255).astype(np.uint8)
  return reconstructed_img


#RGB Images Compression-----------------------

#Unfolding function, given a tensor and a fixed mode i
#computes the i-unfolding of the tensor.
#All_unfoldings, given a tensor computes the number 
#of its dimensions and computes all the i-unfoldings.
#It returns a list of unfoldings.


def all_unfoldings(tensor):
    unfolded_tens = []
    for mode in range(tensor.ndim):
        unfolded_tens.append(np.reshape(np.moveaxis(tensor, mode, 0), (tensor.shape[mode], -1)))
    return unfolded_tens

#--------Mode-i products------------

#mode_i_product, given a tensor, a matrix and the specific mode i,
#computes the mode_i product between tensor and matrix.
#all_modes function, given a tensor and matrix, returns the results,
#of the application of all mode_i products applied sequentially.

def mode_i_product(tensor, matrix, mode):
        res = np.tensordot(matrix, tensor, axes=[1, mode])
        return np.moveaxis(res, 0, mode)

def all_modes(tensor, matrices):
        final_tensor = tensor
        for mode in range(tensor.ndim):
          final_tensor = mode_i_product(final_tensor, matrices[mode], mode)
        return final_tensor


#-----------SVD functions---------------
#complete_factor_matrix computs the SVD of the matrix and returns,
#the matrix containing the left singular eigenvectors.
#svd_factorization computes the left singular eigenvectors of all matrices
#belonging to a list. It returns the list of the U matrices.

def svd_factorization(unfolded_tens):
    num_modes = len(unfolded_tens)
    factors = []
    
    for i in range(num_modes):
        U_i, s, Vh = svd(unfolded_tens[i], full_matrices=False)
        factors.append(U_i)
        
    return factors

#-----------Columns extraction-------
#These two function are specifically designed to
#compute the truncated svd based on the rank of the
#matrices.

def columns_extraction(factors, k_list):
    extracted_factors = []
    for i in range(len(factors)):
        k = k_list[i]
        k = min(k, factors[i].shape[1]) 
        extracted_factors.append(factors[i][:,:k])
    return extracted_factors

#HOSVD computation
def RGB_Compression(tensor, k_list):

  unfolded_A = all_unfoldings(tensor)

  left_matrices = svd_factorization(unfolded_A)

  U_matrices = columns_extraction(left_matrices, k_list)
  U_transposed = [m.T for m in U_matrices]

  classic_S_r = all_modes(tensor, U_transposed)
  classic_A_r = all_modes(classic_S_r, U_matrices)
  return classic_S_r, classic_A_r

def RGB_Reconstruction(recon):
  result_img = np.clip(recon, 0, 255).astype(np.uint8)
  return result_img

