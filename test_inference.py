from inference import predict

label, confidence = predict(r"C:/Users/Rachana Ram/Desktop/Team_03_JustHuman/neha.jpeg")

print("Predicted label:", label)
print("Confidence:", confidence)

if label == 0:
    print("Prediction: Female")
else:
    print("Prediction: Male")
