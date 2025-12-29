import torch
from cnn_model import CNN
from torchvision import transforms
from imageprocessing.imageproc import (preprocess_sheet, detect_staff_lines, remove_staff_lines, 
                                        find_symbol_boxes, extract_note_images, get_staff_line_positions)
import cv2
import matplotlib.pyplot as plt
import os

img = "examplebar1.png" #CAN CHANGE THIS TO PROCESS DIFFERENT SHEET MUSIC IMAGES

class NoteClassifer:
    def __init__(self, model_path='music_note_classifier.pth'):
        # load up our trained model
        self.model = CNN()
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()  # put in eval mode so it doesn't try to train
        
        #we need to transform the input images the same way we did during training
        # otherwise the model won't know what to do with them
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        # the different types of notes we can identify
        self.classes = ["Eighth", "Half", "Quarter", "Sixteenth", "Whole"]
        
        print("CNN Model has been loaded")

    def process_sheet(self, image_path):
        os.makedirs('output1', exist_ok=True)
        classified_notes = []
        
        # load the original sheet music image
        image = cv2.imread(image_path)
        cv2.imwrite(os.path.join('output1', 'original.png'), image)
        print("Processing inputted sheet music image:", image_path)
        
        # convert to binary black/white and grayscale
        binary, gray = preprocess_sheet(image_path)
        cv2.imwrite(os.path.join('output1', 'binary.png'), binary)
        cv2.imwrite(os.path.join('output1', 'gray.png'), gray)
        print("Binary and Gray images prepared")
        
        #detect where the staff lines are
        print("Detecting staff lines...")
        staff = detect_staff_lines(binary)
        staff_line_positions = get_staff_line_positions(staff)
        print(f"Staff line positions: {staff_line_positions}")
        
        #remove the staff lines so we can see the notes better
        print("Removing staff lines...")
        staffless = remove_staff_lines(binary, staff)
        cv2.imwrite(os.path.join('output1', 'staffless.png'), staffless) #debugging purposes
        
        # find where each individual note is located
        print("Finding symbol boxes...")
        symbol_boxes, reconnected = find_symbol_boxes(staffless, image)
        cv2.imwrite(os.path.join('output1', 'reconnected.png'), reconnected) #debugging purposes
        print(f"Found {len(symbol_boxes)} symbol boxes")
        
        #cut out each note into its own 64x64 image
        note_images = extract_note_images(symbol_boxes, reconnected)
        
        # run each note through the CNN to classify it
        for idx, note in enumerate(note_images):
            # save each extracted note so we can debug if needed
            note['image'].save(os.path.join('output1', f'note_{idx}.png'))

            tensor_img = self.transform(note['image']).unsqueeze(0)
            
            # run it through the model and get predictions
            with torch.no_grad():
                outputs = self.model(tensor_img)
                confidence, predicted = torch.max(outputs.data, 1)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
            note_class = self.classes[predicted.item()]
            confidence_prob = probabilities[0][predicted.item()].item() * 100
            if confidence_prob < 95 and confidence_prob >= 80:
                note_class = "Quarter"
            
            # store everything we found about this note
            classified_notes.append({
                "id": idx,
                "class": note_class,
                "confidence": confidence_prob,
                "bbox": note['bbox'],
                "center": note['center']
            })
            x, y = note['center']
            print(f"Note {idx}: Class={note_class}, Confidence={confidence_prob:.2f}%, Center=({x:.1f}, {y:.1f})")
        
        print('Classification complete. Total notes classified:', len(classified_notes))
        
        return classified_notes, image

if __name__ == "__main__":
    classifier = NoteClassifer()
    classified_notes, processed_image = classifier.process_sheet(img) #USE THIS TO PROCESS SHEET MUSIC