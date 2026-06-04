import tensorflow as tf
from keras.models import Sequential
from keras.layers import Conv2D, MaxPool2D, Flatten, Dense
from keras.datasets import mnist
import numpy as np
import os

save_dir = r'C:\Users\win10\Desktop\New folder (6)\CNN\app\trained_models'

os.makedirs(save_dir, exist_ok=True)

save_path = os.path.join(save_dir, 'my_model_1.keras')

(x_train, y_train), (x_test,y_test) = mnist.load_data()

# import matplotlib.pyplot as plt

# plt.imshow(x_train[0], cmap='gray')
# plt.show()

# print(x_test[0:3,0])

model = Sequential()

model.add(Conv2D(32, kernel_size=(3,3), padding='valid', activation='relu', input_shape = (28,28,1) ))
model.add(MaxPool2D(pool_size=(2,2), strides= 1, padding= 'valid'))
model.add(Conv2D(32, kernel_size=(3,3), padding='valid', activation= 'relu'))
model.add(MaxPool2D(pool_size=(2,2), strides= 1, padding= 'valid'))

model.add(Flatten())

model.add(Dense(128, activation= 'relu'))
model.add(Dense(10, activation= 'sigmoid'))

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

histroy = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=32,
)
model.save(save_path)

loss, accuracy = model.evaluate(x_test,y_test)

print("Loss", loss)
print("Accuracy", accuracy)
