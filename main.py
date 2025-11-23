import pygame
import math
import random
from mlp_module import Self_Driving
import torch
import numpy as np
# --- SETUP ---
pygame.init()
WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock = pygame.time.Clock()
training_data = []
record_data = True

# --- MODEL IMPORT ---
model = Self_Driving()
model.load_state_dict(torch.load('self_driving.pt'))

# --- COLORS ---
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)  # GOAL
RED = (255, 0, 0)    # DEATH BLOCKS
CYAN = (0, 255, 255) # CAR

# --- CLASSES ---
class Obstacle:
    def __init__(self, x, y, w, h):
        self.rect = pygame.Rect(x, y, w, h)
        
    def draw(self, surface):
        pygame.draw.rect(surface, RED, self.rect)

class Car:
    def __init__(self, x, y):
        self.start_x = x
        self.start_y = y
        self.reset()
        
    def reset(self):
        self.x = self.start_x
        self.y = self.start_y
        self.angle = 0
        self.speed = 0
        self.alive = True
        
    def move(self):
        if not self.alive: return
        rad = math.radians(self.angle)
        self.x += math.cos(rad) * self.speed
        self.y -= math.sin(rad) * self.speed 

    def draw(self, surface):
        color = CYAN if self.alive else (100, 100, 100) # Turn grey if dead
        pygame.draw.circle(surface, color, (int(self.x), int(self.y)), 10)
        
        # Nose pointer
        rad = math.radians(self.angle)
        nose_x = self.x + math.cos(rad) * 20
        nose_y = self.y - math.sin(rad) * 20
        pygame.draw.line(surface, WHITE, (self.x, self.y), (nose_x, nose_y), 2)

    def check_collision(self, obstacles):
        # Simple box collision for 'Death'
        car_rect = pygame.Rect(self.x - 10, self.y - 10, 20, 20)
        
        # Check Screen Borders
        if self.x < 0 or self.x > WIDTH or self.y < 0 or self.y > HEIGHT:
            self.alive = False
            
        # Check Blocks
        for ob in obstacles:
            if car_rect.colliderect(ob.rect):
                self.alive = False

    def cast_rays(self, walls, screen_width, screen_height):
        start = (self.x, self.y)
        sensors = [] # We will store (distance, hit_point) tuples
        
        # The 5 Ray Angles relative to Car Heading
        ray_angles = [-60, -30, 0, 30, 60] 
        
        for angle in ray_angles:
            # 1. Calculate Ray Direction Vector
            rad = math.radians(self.angle + angle)
            # Ray length is arbitrary (say 1000px) just to ensure it hits screen edge
            ray_dir_x = math.cos(rad) * 1000
            ray_dir_y = -math.sin(rad) * 1000 
            
            closest_dist = 1000
            closest_pt = None
            
            # 2. Define all lines to check (Screen Borders + Obstacles)
            lines_to_check = []
            
            # Screen Borders (Top, Bottom, Left, Right)
            lines_to_check.append(((0,0), (screen_width, 0)))      # Top
            lines_to_check.append(((0,screen_height), (screen_width, screen_height))) # Bottom
            lines_to_check.append(((0,0), (0, screen_height)))     # Left
            lines_to_check.append(((screen_width,0), (screen_width, screen_height))) # Right
            
            # Obstacles (Each block has 4 walls)
            for ob in walls:
                r = ob.rect
                # Top, Bottom, Left, Right edges of the block
                lines_to_check.append(( (r.left, r.top), (r.right, r.top) ))
                lines_to_check.append(( (r.left, r.bottom), (r.right, r.bottom) ))
                lines_to_check.append(( (r.left, r.top), (r.left, r.bottom) ))
                lines_to_check.append(( (r.right, r.top), (r.right, r.bottom) ))

            # 3. Find Closest Intersection
            for p1, p2 in lines_to_check:
                result = get_intersection(start, (ray_dir_x, ray_dir_y), p1, p2)
                if result:
                    pt, dist_ratio = result
                    # The 't' from intersection is a ratio of the ray length (1000)
                    # Real distance = t * 1000
                    real_dist = dist_ratio * 1000
                    
                    if real_dist < closest_dist:
                        closest_dist = real_dist
                        closest_pt = pt

            sensors.append((closest_dist, closest_pt))
            
        return sensors
    
    

# --- HELPER FUNCTIONS ---
def get_intersection(ray_start, ray_dir, wall_start, wall_end):
    px, py = ray_start
    rx, ry = ray_dir
    qx, qy = wall_start
    sx, sy = wall_end[0] - qx, wall_end[1] - qy

    r_cross_s = rx * sy - ry * sx
    if r_cross_s == 0: return None # Parallel

    t = ((qx - px) * sy - (qy - py) * sx) / r_cross_s
    u = ((qx - px) * ry - (qy - py) * rx) / r_cross_s

    if t > 0 and 0 <= u <= 1:
        hit_x = px + t * rx
        hit_y = py + t * ry
        return (hit_x, hit_y), t # Return point and distance
    return None

def generate_level(player=None):
    blocks = []
    
    # 1. GENERATE BLOCKS (Safely)
    # We try 10 times to make blocks
    while len(blocks) < 10:
        bx = random.randint(100, 700)
        by = random.randint(50, 550)
        new_block = Obstacle(bx, by, 50, 50)
        
        # Check collision with existing blocks (optional, prevents mega-clumps)
        collides = False
        for b in blocks:
            if new_block.rect.colliderect(b.rect):
                collides = True
                break
        
        # Check collision with Player Start (if passed)
        if player:
            player_rect = pygame.Rect(player.x - 20, player.y - 20, 40, 40)
            if new_block.rect.colliderect(player_rect):
                collides = True

        if not collides:
            blocks.append(new_block)
    
    # 2. GENERATE TARGET (Safely)
    while True:
        tx = random.randint(600, 750)
        ty = random.randint(100, 500)
        
        # Create a 'virtual' rectangle for the target to test collisions
        # We make it slightly bigger (40x40) to ensure a gap
        target_rect = pygame.Rect(tx - 20, ty - 20, 40, 40)
        
        collides = False
        for b in blocks:
            if target_rect.colliderect(b.rect):
                collides = True
                break
        
        # If no collision, we found a valid spot!
        if not collides:
            return blocks, (tx, ty)

# --- MAIN LOOP ---
player = Car(50, 300) # Start on left
obstacles, target = generate_level()
running = True


while running:
    # 1. INPUTS
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_r: # Press 'R' to reset level
                player.reset()
                obstacles, target = generate_level()


    sensor_data = player.cast_rays(obstacles,WIDTH,HEIGHT)
    row = [ (s[0] / 1000.0) for s in sensor_data ]
    
    dx = target[0] - player.x
    dy = target[1] - player.y
    rad = math.atan2(-dy, dx) # Target global angle
    global_deg = math.degrees(rad)
    angle_diff = (global_deg - player.angle + 180) % 360 - 180
    normalized_angle = angle_diff / 180.0
    row.append(normalized_angle)
    
    my_tensor = torch.tensor(row, dtype=torch.float32)
    inter_tensor = model.forward(my_tensor)
    steering_command = np.argmax(inter_tensor.detach().numpy()) - 1
    if player.alive:
        player.angle += 5*steering_command 
        player.speed = 2
        player.move()
    else:
        player.reset()
        obstacles, target = generate_level()

    # 2. LOGIC
    player.move()
    player.check_collision(obstacles)
    
    for dist, pt in sensor_data:
        if pt:
            pygame.draw.line(screen, (255, 255, 0), (player.x, player.y), pt, 1)
    # Check Win Condition
    dist_to_goal = math.hypot(player.x - target[0], player.y - target[1])
    if dist_to_goal < 30:
        print("GOAL REACHED!")
        player.reset()
        obstacles, target = generate_level()

    # 3. DRAW
    screen.fill(BLACK)
    for ob in obstacles:
        ob.draw(screen)
    pygame.draw.circle(screen, GREEN, target, 15) # Draw Goal
    player.draw(screen)
    
    pygame.display.flip()
    clock.tick(60)

pygame.quit()
