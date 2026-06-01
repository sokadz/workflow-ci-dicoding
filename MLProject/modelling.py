import tensorflow as tf
import mlflow
import mlflow.keras

def main():
    mlflow.autolog()
    
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        "oxford_preprocessing/train",
        image_size=(224, 224),
        batch_size=16
    )
    
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), 
        include_top=False, 
        weights='imagenet'
    )
    base_model.trainable = False
    
    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(102, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam', 
        loss='sparse_categorical_crossentropy', 
        metrics=['accuracy']
    )
    
    # Start MLflow run
    with mlflow.start_run():
        print("Starting training process for CI...")
        
        model.fit(train_dataset, epochs=1)
        
        mlflow.keras.log_model(model, "model")
        
        print("Model training and logging completed successfully.")

if __name__ == "__main__":
    main()