import os
import time

# 2D canvas dimensions
WIDTH = 40
HEIGHT = 7

# Two poses for the running legs and arms
pose_1 = [
    "  O  ",
    " /|\\ ",
    " / \\ "
]

pose_2 = [
    "  O  ",
    " -|- ",
    "  |  "
]

poses = [pose_1, pose_2]

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

try:
    x_pos = 0
    step = 0
    
    while True:
        clear_screen()
        
        # Create an empty 2D grid filled with spaces
        canvas = [[" " for _ in range(WIDTH)] for _ in range(HEIGHT)]
        
        # Draw the ground along the bottom row
        for x in range(WIDTH):
            canvas[HEIGHT - 1][x] = "="
            
        # Select the current running pose
        current_pose = poses[step % 2]
        
        # Place the character onto the 2D grid at (x_pos, y_offset)
        y_offset = 3  # Places feet right above the ground
        for row_idx, line in enumerate(current_pose):
            for col_idx, char in enumerate(line):
                draw_x = (x_pos + col_idx) % WIDTH  # Wraps around screen edge
                canvas[y_offset + row_idx][draw_x] = char
                
        # Print the 2D canvas line by line
        for row in canvas:
            print("".join(row))
            
        # Update position and animation frame
        x_pos = (x_pos + 1) % WIDTH
        step += 1
        time.sleep(0.1)

except KeyboardInterrupt:
    print("\nAnimation stopped!")
