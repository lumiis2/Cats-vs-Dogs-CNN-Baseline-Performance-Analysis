import csv
import os

import cv2  # OpenCV para tratamento de imagens
import matplotlib.pyplot as plt
import numpy as np

from keras.layers import Rescaling
from keras.layers.convolutional import Conv2D, MaxPooling2D
from keras.layers.core import Activation, Dense, Flatten
from keras.models import Sequential
from keras.optimizers import Adam
from keras.callbacks import ModelCheckpoint, EarlyStopping 
from keras.layers import BatchNormalization
from keras.layers import Dropout

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from tensorflow.data import AUTOTUNE
from tensorflow.keras.callbacks import Callback
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten, Dense, Activation,
                                     Dropout, BatchNormalization)

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from keras.models import load_model


class MetricsCallback(Callback):
    def __init__(self, val_data, train_csv="metrics_train.csv", val_csv="metrics_validation.csv"):
        super().__init__()
        self.val_data = val_data
        self.train_csv = train_csv
        self.val_csv = val_csv

        # Cria os arquivos com cabeçalho se ainda não existirem
        if not os.path.exists(self.train_csv):
            with open(self.train_csv, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['epoch', 'loss', 'accuracy'])

        if not os.path.exists(self.val_csv):
            with open(self.val_csv, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['epoch', 'loss', 'accuracy', 'precision', 'recall', 'f1'])

        self.train_losses = []
        self.train_accuracies = []

        self.val_losses = []
        self.val_accuracies = []
        self.val_precisions = []
        self.val_recalls = []
        self.val_f1s = []

    def on_epoch_end(self, epoch, logs=None):
        train_loss = logs.get('loss')
        train_accuracy = logs.get('accuracy')
        val_loss = logs.get('val_loss')
        val_accuracy = logs.get('val_accuracy')

        self.train_losses.append(train_loss)
        self.train_accuracies.append(train_accuracy)

        with open(self.train_csv, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, train_loss, train_accuracy])

        y_true = []
        y_pred = []
        for x_batch, y_batch in self.val_data:
            preds = self.model.predict(x_batch)
            y_true.extend(np.argmax(y_batch.numpy(), axis=1))
            y_pred.extend(np.argmax(preds, axis=1))

        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')

        self.val_losses.append(val_loss)
        self.val_accuracies.append(val_accuracy)
        self.val_precisions.append(precision)
        self.val_recalls.append(recall)
        self.val_f1s.append(f1)

        print(f"\n[Época {epoch+1}] Train Loss={train_loss:.4f}, Train Acc={train_accuracy:.4f} | "
              f"Val Loss={val_loss:.4f}, Val Acc={val_accuracy:.4f}, Prec={precision:.4f}, "
              f"Rec={recall:.4f}, F1={f1:.4f}")

        with open(self.val_csv, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, val_loss, val_accuracy, precision, recall, f1])

    def get_metrics(self):
        return {
            'train': {
                'losses': self.train_losses,
                'accuracies': self.train_accuracies,
            },
            'validation': {
                'losses': self.val_losses,
                'accuracies': self.val_accuracies,
                'precisions': self.val_precisions,
                'recalls': self.val_recalls,
                'f1s': self.val_f1s
            }
        }
    
def create_lenet(input_shape):
    """
    Cria uma mini arquitetura lenet

    Args:
        input_shape: Uma lista de três valores inteiros que definem a forma de\
                entrada da rede. Exemplo: [100, 100, 3]

    Returns:
        Um modelo sequencial, seguindo a arquitetura lenet
    """
    # Definimos que estamos criando um modelo sequencial
    model = Sequential()

    # Primeira camada do modelo:
    model.add(Conv2D(20, (5, 5), padding="same", input_shape=input_shape))
    model.add(Activation("relu"))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    # Segunda camada do modelo:
    model.add(Conv2D(50, (5, 5), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    # Primeira camada fully connected
    model.add(Flatten())
    model.add(Dense(500))
    model.add(Activation("relu"))

    # Classificador softmax
    model.add(Dense(classes))
    model.add(Activation("softmax"))
    return model

if __name__ == "__main__":

    train_path = "../dataset/train"
    test_path = "../dataset/test"

    models_path = "models"
    width, height, depth = 100, 100, 3
    classes = 2
    epochs = 10
    init_lr = 1e-4
    batch_size = 16
    input_shape = (height, width, depth)
    save_model_loss = os.path.join(models_path, "best_lenet_loss_hyperparams.model")  # arquivo fixo para melhor modelo (salvo apenas o melhor!)
    save_model_acc = os.path.join(models_path, "best_lenet_acc_hyperparams.model")
    train_csv_name = "metrics_train_hyperparams.csv"
    val_csv_name = "metrics_validation_hyperparams.csv"
    color_mode = {1:"grayscale", 3: "rgb"}

    os.makedirs(models_path, exist_ok=True)

    train_ds = image_dataset_from_directory(
        train_path,
        seed=123,
        label_mode='categorical',
        validation_split=0.3,
        subset="training",
        color_mode=color_mode[depth],
        image_size=(height, width),
        batch_size=batch_size
    )

    val_ds = image_dataset_from_directory(
        train_path,
        seed=123,
        label_mode='categorical',
        validation_split=0.3,
        subset="validation",
        color_mode=color_mode[depth],
        image_size=(height, width),
        batch_size=batch_size
    )

    test_ds = image_dataset_from_directory(
        test_path,
        seed=123,
        label_mode='categorical',
        color_mode=color_mode[depth],
        image_size=(height, width),
        batch_size=batch_size
    )

    rescaling_layer = Rescaling(1./255)
    train_ds = train_ds.map(lambda x, y: (rescaling_layer(x), y), num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: (rescaling_layer(x), y), num_parallel_calls=AUTOTUNE)
    test_ds = test_ds.map(lambda x, y: (rescaling_layer(x), y), num_parallel_calls=AUTOTUNE)


    model = create_lenet(input_shape)
    opt = Adam(lr=init_lr, decay=init_lr / epochs)

    model.compile(
        loss="categorical_crossentropy",
        optimizer=opt,
        metrics=["accuracy"]
    )
    model.summary()

    print("\nTraining network")


    checkpoint_loss = ModelCheckpoint(
        os.path.join(models_path, save_model_loss),
        monitor='val_loss',
        verbose=1,
        save_best_only=True,
        mode='min'
    )

    checkpoint_acc = ModelCheckpoint(
        os.path.join(models_path, save_model_acc),
        monitor='val_accuracy',
        verbose=1,
        save_best_only=True,
        mode='max'
    )

    early_stopping = EarlyStopping(
            monitor='val_loss',       
            patience=3,               
            verbose=1,
            restore_best_weights=True
        )

    metrics_callback = MetricsCallback(val_ds, train_csv=train_csv_name, val_csv=val_csv_name)
    callbacks_list = [checkpoint_loss, checkpoint_acc, early_stopping, metrics_callback]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        verbose=1,
        callbacks=callbacks_list
    )

    metrics = metrics_callback.get_metrics()
    print(metrics)
