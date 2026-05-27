import cv2
import numpy as np

# =========================================================
# 1. HÀM TỰ VIẾT (FROM SCRATCH)
# =========================================================
def tinh_tich_chap_2d(anh_goc, bo_loc):
    hang_anh, cot_anh = anh_goc.shape
    hang_loc, cot_loc = bo_loc.shape
    
    hang_kq = hang_anh - hang_loc + 1
    cot_kq = cot_anh - cot_loc + 1
    
    anh_ket_qua = np.zeros((hang_kq, cot_kq))
    
    for i in range(hang_kq):
        for j in range(cot_kq):
            vung_anh_quet = anh_goc[i : i + hang_loc, j : j + cot_loc]
            tong_tich = np.sum(vung_anh_quet * bo_loc)
            anh_ket_qua[i, j] = tong_tich
            
    return anh_ket_qua

# =========================================================
# ĐỌC ẢNH VÀ CHUẨN BỊ BỘ LỌC
# =========================================================
# Đọc ảnh ở dạng ảnh xám (Grayscale) vì hàm tích chập của mình nhận ảnh 2D
# (Nhớ đổi lại đuôi .png nếu ảnh của bạn là png nhé)
anh_goc = cv2.imread('anh_cua_toi.jpg', cv2.IMREAD_GRAYSCALE)

if anh_goc is None:
    print("LỖI: Không tìm thấy file 'anh_cua_toi.jpg'. Bạn hãy kiểm tra lại tên file nhé!")
    exit()

# Chuyển ảnh sang kiểu dữ liệu float32 để tính toán không bị mất dấu/tràn số
anh_goc = anh_goc.astype(np.float32)

# Khai báo Bộ lọc Sobel X (Dùng để dò các đường thẳng đứng - chiều dọc)
# Ma trận này lấy đúng theo chuẩn toán học trong link thầy gửi
bo_loc_sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float32)


# =========================================================
# CHẠY THỬ VỚI HÀM TỰ VIẾT
# =========================================================
ket_qua_tu_viet = tinh_tich_chap_2d(anh_goc, bo_loc_sobel_x)

# Vì tích chập có thể ra số âm, ta cần lấy giá trị tuyệt đối 
# và chuyển về dạng ảnh 8-bit (0-255) để hiển thị được
ket_qua_tu_viet = np.absolute(ket_qua_tu_viet)
ket_qua_tu_viet = np.clip(ket_qua_tu_viet, 0, 255).astype(np.uint8)


# =========================================================
# CHẠY THỬ VỚI THƯ VIỆN OPENCV
# =========================================================
# cv2.CV_64F có nghĩa là dùng kiểu dữ liệu float 64-bit để không bị mất nét âm
# dx=1, dy=0 có nghĩa là tính toán theo trục X (Sobel X)
# ksize=3 có nghĩa là kích thước bộ lọc 3x3
sobel_x_opencv = cv2.Sobel(anh_goc, cv2.CV_64F, dx=1, dy=0, ksize=3)
ket_qua_opencv = np.absolute(sobel_x_opencv)
ket_qua_opencv = np.clip(ket_qua_opencv, 0, 255).astype(np.uint8)


# =========================================================
# HIỂN THỊ KẾT QUẢ LÊN MÀN HÌNH
# =========================================================
cv2.imshow('1. Anh Goc', anh_goc.astype(np.uint8))
cv2.imshow('2. Do Canh Bang Ham Tu Viet', ket_qua_tu_viet)
cv2.imshow('3. Do Canh Bang OpenCV', ket_qua_opencv)

print("Đang hiển thị ảnh. Nhấn một phím bất kỳ trên bàn phím để tắt cửa sổ ảnh.")
cv2.waitKey(0) # Đợi bạn nhấn phím bất kỳ để đóng cửa sổ ảnh lại
cv2.destroyAllWindows()