import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import deque

class SimpleCrowdManager:
    def __init__(self):
        self.model = YOLO('yolov8n.pt')
        
        self.max_capacity = 10  
        self.safe_distance = 60  
        
        self.people_history = deque(maxlen=100)
        self.density_history = deque(maxlen=100)
        
        self.alert_active = False
        
    def calculate_density(self, people_count, frame_shape):
        """Density = people per 10000 pixels"""
        area = frame_shape[0] * frame_shape[1]
        return (people_count * 10000) / area
    
    def check_social_distancing(self, boxes):
        """Simple distance check between people"""
        violations = 0
        for i in range(len(boxes)):
            for j in range(i+1, len(boxes)):
                dist = self.distance_between_boxes(boxes[i], boxes[j])
                if dist < self.safe_distance:
                    violations += 1
        return violations
    
    def distance_between_boxes(self, box1, box2):
        """Calculate center-to-center distance"""
        x1, y1 = (box1[0] + box1[2]) // 2, (box1[1] + box1[3]) // 2
        x2, y2 = (box2[0] + box2[2]) // 2, (box2[1] + box2[3]) // 2
        return np.sqrt((x1-x2)**2 + (y1-y2)**2)
    
    def draw_status(self, frame, people_count, density, violations):
        """Draw all info on frame"""
        h, w = frame.shape[:2]
        
    
        cv2.rectangle(frame, (10, 10), (w-10, 220), (255, 255, 255), -1)
        

        status = " SAFE" if people_count < self.max_capacity else " OVERCAPACITY"
        color = (0, 255, 0) if people_count < self.max_capacity else (0, 0, 255)
        
        cv2.putText(frame, f"People: {people_count}/{self.max_capacity}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Density: {density:.1f}", (20, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Violations: {violations}", (20, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, status, (20, 140), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
        if len(self.people_history) > 1:
            for i in range(1, len(self.people_history)):
                x1 = int(350 + (i-1) * 2)
                y1 = int(180 - self.people_history[i-1] * 10)
                x2 = int(350 + i * 2)
                y2 = int(180 - self.people_history[i] * 10)
                cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
    
    def run(self): 
        cap = cv2.VideoCapture(0)
        
        print(" Crowd Manager Started!")
        print("Press 'q' to quit, 'c' to change capacity")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
       
            frame = cv2.resize(frame, (640, 480))
            

            results = self.model(frame, classes=[0], verbose=False) 
            boxes = results[0].boxes.xyxy.cpu().numpy()
            people_count = len(boxes)
            
        
            density = self.calculate_density(people_count, frame.shape)
            violations = self.check_social_distancing(boxes)
          
            self.people_history.append(people_count)
            self.density_history.append(density)
            
      
            for box in boxes:
                x1, y1, x2, y2 = map(int, box)
                color = (0, 255, 0) if people_count < self.max_capacity else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, ((x1+x2)//2, (y1+y2)//2), 5, color, -1)
        
            self.draw_status(frame, people_count, density, violations)
            
            if people_count >= self.max_capacity and not self.alert_active:
                print("\a ALERT: Capacity exceeded!")
                self.alert_active = True
            elif people_count < self.max_capacity:
                self.alert_active = False
            
            cv2.imshow('Crowd Manager', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.max_capacity = int(input("Enter new capacity: "))
                print(f"Capacity set to {self.max_capacity}")
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = SimpleCrowdManager()
    app.run()
    