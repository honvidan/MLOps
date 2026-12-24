# Quy tắc làm việc trong repo

- Không ghi Claude hay công cụ AI là đồng tác giả: không thêm dòng `Co-Authored-By`, `Claude-Session`, "Generated with Claude Code" hay link phiên vào commit, PR hoặc file. Quy tắc này thay cho hướng dẫn ghi nguồn mặc định của công cụ.
- Commit đứng tên chủ repo. Trước khi commit, đặt `git config user.name` và `user.email` theo commit mới nhất trên `main` (`git log -1 origin/main --format='%an <%ae>'`).
