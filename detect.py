import os
import sys
from ultralytics import YOLO

def main():
    print("=" * 60)
    print("      YOLOv8 Object Detection Quickstart Script")
    print("=" * 60)

    # Define the model to load
    model_name = "yolov8n.pt"
    print(f"[*] Loading pre-trained model: {model_name}")
    
    try:
        # Load a pre-trained YOLOv8n model
        # (This automatically downloads the model file from Ultralytics if not found locally)
        model = YOLO(model_name)
        print("[+] Model loaded successfully!")
    except Exception as e:
        print(f"[-] Error loading model: {e}")
        sys.exit(1)

    # Define the source image (using the standard Ultralytics bus image)
    source_img = "https://ultralytics.com/images/bus.jpg"
    print(f"[*] Running object detection on image: {source_img}")

    try:
        # Run inference on the source image
        results = model(source_img)
        print("[+] Inference completed successfully!")
        
        # Save the annotated image to results.jpg in the workspace root
        for result in results:
            output_filename = "results.jpg"
            result.save(filename=output_filename)
            print(f"[+] Saved annotated image to: {os.path.abspath(output_filename)}")
            
            # Print detected classes and bounding box details for user visibility
            print("\n--- Detection Results ---")
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                confidence = float(box.conf[0])
                print(f"Detected: {class_name} with confidence: {confidence:.2f}")
            print("-" * 25)

    except Exception as e:
        print(f"[-] Error running inference: {e}")
        sys.exit(1)

    print("\n[+] YOLOv8 quickstart task complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
