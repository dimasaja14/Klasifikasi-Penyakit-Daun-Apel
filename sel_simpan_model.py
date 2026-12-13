# Tempel sebagai SEL BARU di notebook. Jalankan bagian 1-7 dulu (bagian 8 tidak perlu).
keras.backend.clear_session()
keras.utils.set_random_seed(42)
(Xtr, ytr), (Xva, yva), (Xte, yte) = get_split(False)            # Skenario 2: tanpa CLAHE
model, base = build_model("mobilenetv2", augment=True)           # + augmentasi

def es():
    return keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)

compile_model(model, LR_HEAD)
model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EP_HEAD, batch_size=BATCH,
          class_weight=CLASS_WEIGHT, callbacks=[es()])
unfreeze(base, "mobilenetv2")
compile_model(model, LR_FINETUNE)
model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=MAX_EPOCHS - EP_HEAD, batch_size=BATCH,
          class_weight=CLASS_WEIGHT, callbacks=[es()])

m = compute_metrics(yte, model.predict(Xte, verbose=0))
print(f"Akurasi uji {m['akurasi']:.2f}% | F1 makro {m['f1_makro']:.2f}%")
print("Urutan kelas:", CLASS_NAMES)

model.save("/content/model.keras")
from google.colab import files
files.download("/content/model.keras")
