from rfdetr import RFDETRNano

model = RFDETRNano()
model.train(
    dataset_dir="/home/alban/rfdetr_runs/Kiri_Detection01.coco",
    epochs=50,
    batch_size=4,
    grad_accum_steps=4,
    lr=1e-4,
    output_dir="/home/alban/rfdetr_runs/output_Kiri_Detection01"
)
