import os
import csv
import cv2 # OpenCV ou cv2 para tratamento de imagens;
import numpy as np # Numpy para trabalharmos com matrizes n-dimensionais
import matplotlib.pyplot as plt
from keras.models import Sequential # Importando modelo sequencial
from keras.layers.convolutional import Conv2D, MaxPooling2D # Camada de convolução e max pooling
from keras.layers.core import Activation, Flatten, Dense # Camada da função de ativação, flatten, entre outros
from keras.layers import Rescaling # Camada de escalonamento
from keras.optimizers import Adam # optimizador Adam
from keras.callbacks import ModelCheckpoint # Classe utilizada para acompanhamento durante o treinamento onde definimos os atributos que serão considerados para avaliação
from tensorflow.data import AUTOTUNE
from tensorflow.keras.utils import image_dataset_from_directory # Função que carrega o dataset de um diretóri
from tensorflow.keras.callbacks import Callback

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

class MetricsCallback(Callback):
    def __init__(self, val_data, csv_path="metrics.csv"):
        super().__init__()
        self.val_data = val_data
        self.csv_path = csv_path
        self.losses = []
        self.accuracies = []
        self.precisions = []
        self.recalls = []
        self.f1s = []

        if not os.path.exists(self.csv_path):
            with open(self.csv_path, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['epoch', 'loss', 'accuracy', 'precision', 'recall', 'f1'])

    def on_epoch_end(self, epoch, logs=None):
        loss = logs.get('loss')
        accuracy = logs.get('accuracy')

        y_true = []
        y_pred = []
        for x_batch, y_batch in self.val_data:
            preds = self.model.predict(x_batch)
            y_true.extend(np.argmax(y_batch.numpy(), axis=1))
            y_pred.extend(np.argmax(preds, axis=1))

        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')

        self.losses.append(loss)
        self.accuracies.append(accuracy)
        self.precisions.append(precision)
        self.recalls.append(recall)
        self.f1s.append(f1)

        print(f"\nÉpoca {epoch+1}: Loss={loss:.4f}, Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")

        with open(self.csv_path, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, loss, accuracy, precision, recall, f1])

    def get_metrics(self):
        return {
            'losses': self.losses,
            'accuracies': self.accuracies,
            'precisions': self.precisions,
            'recalls': self.recalls,
            'f1s': self.f1s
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
    train_path = "./dataset/train"
    test_path = "./dataset/test"

    models_path = "models" # Defina aqui onde serão salvos os modelos na sua maquina
    width = 100 # Tamanho da largura da janela que será utilizada pelo modelo
    height = 100 # Tamanho da altura da janela que será utilizada pelo modelo
    depth = 1 # Profundidade das janelas utilizadas pelo modelo, caso seja RGB use 3, caso escala de cinza 1
    classes = 2 # Quantidade de classes que o modelo utilizará
    epochs = 10 # Quantidade de épocas (a quantidade de iterações que o modelo realizará durante o treinamento)
    init_lr = 1e-3 # Taxa de aprendizado a ser utilizado pelo optimizador
    batch_size = 32 # Tamanho dos lotes utilizados por cada epoca
    input_shape = (height, width, depth) # entrada do modelo
    save_model = os.path.join(models_path, "lenet-{epoch:02d}-{accuracy:.3f}-{val_accuracy:.3f}.model")
    color_mode = {1:"grayscale", 3: "rgb"} # Usado para selecionar o colormode em função da variável depth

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

    model = create_lenet(input_shape)

    opt = Adam(lr=init_lr, decay=init_lr / epochs)

    model.compile(loss="categorical_crossentropy", optimizer=opt, metrics=["accuracy"])
    model.summary()

    print("\nTraining network")

    
    checkpoint_loss = ModelCheckpoint(
        os.path.join(models_path, "best_lenet_loss.model"),
        monitor='val_loss',
        verbose=1,
        save_best_only=True,
        mode='min'
    )

    checkpoint_acc = ModelCheckpoint(
        os.path.join(models_path, "best_lenet_acc.model"),
        monitor='val_accuracy',
        verbose=1,
        save_best_only=True,
        mode='max'
    )

    metrics_callback = MetricsCallback(val_ds, csv_path="metrics.csv")

    callbacks_list = [checkpoint_loss, checkpoint_acc, metrics_callback]

    H = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        verbose=1,
        callbacks=callbacks_list
    )

    metrics = metrics_callback.get_metrics()
    print(metrics)

