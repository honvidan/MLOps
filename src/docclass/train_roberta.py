"""Stage `train_roberta`: fine-tune RoBERTa, cùng code và cách chấm với DistilBERT, tham số ở mục `roberta`.

    python -m docclass.train_roberta                     # train trên toàn bộ dữ liệu (cần GPU)
    python -m docclass.train_roberta --pretrained DIR    # dùng model đã fine-tune sẵn (vd. từ Colab), không train
Kết quả: models/roberta/ và reports/metrics_roberta.json. Không đụng tới models/distilbert/.
"""
from docclass.train_distilbert import main

if __name__ == "__main__":
    main("roberta")
