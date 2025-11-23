import pygame
import math
import random
import csv

# --- SETUP ---
pygame.init()
WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock = pygame.time.Clock()
training_data = []
record_data = True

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

def get_teacher_steering(car, target_pos, obstacles, sensors):
    # 1. ATTRACTION VECTOR (To Goal)
    # Vector form Car -> Target
    dx = target_pos[0] - car.x
    dy = target_pos[1] - car.y
    dist_to_target = math.hypot(dx, dy)
    
    # Normalize and scale (Base attraction force)
    # We want a constant pull towards the goal
    if dist_to_target > 0:
        goal_vec_x = (dx / dist_to_target) * 1.0 
        goal_vec_y = (dy / dist_to_target) * 1.0
    else:
        goal_vec_x, goal_vec_y = 0, 0

    # 2. REPULSION VECTORS (From Sensors)
    repulsion_x = 0
    repulsion_y = 0
    
    # sensors should be a list of (distance, hit_point) for each ray
    # We assume you have 5 rays at angles [-60, -30, 0, 30, 60] relative to car
    sensor_angles = [-60, -30, 0, 30, 60]
    
    for i, (dist, _) in enumerate(sensors):
        # Only repel if obstacle is close (e.g., < 100 pixels)
        if dist < 100:
            # Calculate repulsion strength (Inverse Square Law works best)
            # The closer the wall, the drastically stronger the push
            strength = 3000 / (dist ** 2)
            
            # Calculate the angle of this specific ray in WORLD space
            # (Car Angle + Sensor Relative Angle)
            ray_angle_rad = math.radians(car.angle + sensor_angles[i])
            
            # Vector points OPPOSITE to the ray (pushing car away)
            # Note: math.cos(angle + pi) is just -math.cos(angle)
            rep_vec_x = -math.cos(ray_angle_rad) * strength
            # y is usually flipped in Pygame, so we simply subtract or add carefully.
            # If ray goes DOWN (positive y), we want to push UP (negative y).
            rep_vec_y = math.sin(ray_angle_rad) * strength 
            
            repulsion_x += rep_vec_x
            repulsion_y += rep_vec_y

    # 3. SUMMATION (The "Net Force")
    final_x = goal_vec_x + repulsion_x
    final_y = goal_vec_y + repulsion_y
    
    # 4. CONVERT TO STEERING ANGLE
    # We have a desired vector (final_x, final_y). 
    # We need to turn the car's "nose" to face this vector.
    
    desired_angle_rad = math.atan2(-final_y, final_x) # -y because pygame
    desired_angle_deg = math.degrees(desired_angle_rad)
    
    # Calculate difference between current heading and desired heading
    angle_diff = desired_angle_deg - car.angle
    
    # Normalize angle to [-180, 180] so we don't turn 350 degrees left instead of 10 right
    angle_diff = (angle_diff + 180) % 360 - 180
    
    # 5. SIMPLE P-CONTROLLER
    # If angle_diff is positive, turn LEFT. If negative, turn RIGHT.
    if angle_diff > 5:
        return 1  # Turn Left
    elif angle_diff < -5:
        return -1 # Turn Right
    else:
        return 0  # Go Straight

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

    steering_command = get_teacher_steering(player, target, obstacles,sensor_data)

    if record_data and player.alive:
    # A. Extract & Normalize Sensor Distances (0 to 1)
    # sensor_data is [(dist, pt), ...] -> we just want dist / 1000
        row = [ (s[0] / 1000.0) for s in sensor_data ]
    
    # B. Calculate & Normalize Target Angle (-1 to 1)
    # We need the same angle math again to save it as a feature
        dx = target[0] - player.x
        dy = target[1] - player.y
        rad = math.atan2(-dy, dx) # Target global angle
        global_deg = math.degrees(rad)
    # Diff relative to car heading
        angle_diff = (global_deg - player.angle + 180) % 360 - 180
    
    # Normalize: -1 (Left), 0 (Straight), 1 (Right)
        normalized_angle = angle_diff / 180.0
        row.append(normalized_angle)
    
    # C. Append the Label (Action)
    # steering_command is -1, 0, or 1
        row.append(steering_command)
    
    # D. Save to memory
        training_data.append(row)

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

# SAVE TO CSV
print(f"Recording finished. Saving {len(training_data)} samples...")

with open('self_driving_data.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    # Optional: Write Header
    writer.writerow(["Ray1", "Ray2", "Ray3", "Ray4", "Ray5", "TargetAngle", "Action"])
    writer.writerows(training_data)

print("Data saved to self_driving_data.csv!")