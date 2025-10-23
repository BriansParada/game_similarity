import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
import time
import json
import re

class SteamGameSimilarity:
    def __init__(self):
        self.base_url = "https://store.steampowered.com/api"
        self.games_data = []
        self.game_id_map = {}
        
    def get_app_details(self, app_id):
        """Get game details from Steam API"""
        url = f"{self.base_url}/appdetails?appids={app_id}"
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data and str(app_id) in data and data[str(app_id)].get('success'):
                    return data[str(app_id)]['data']
            return None
        except Exception as e:
            print(f"Error fetching app {app_id}: {e}")
            return None
    
    def get_steamspy_data(self, app_id):
        """Get additional data from SteamSpy API"""
        url = f"https://steamspy.com/api.php?request=appdetails&appid={app_id}"
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                return response.json()
            return None
        except:
            return None
    
    def parse_owners_to_number(self, owners_str):
        """Convert SteamSpy owner string to numeric value"""
        if not owners_str or not isinstance(owners_str, str):
            return 0
        
        # Handle formats like "10,000,000-20,000,000" or "5,000,000"
        try:
            # Extract numbers and take the average if it's a range
            numbers = re.findall(r'[\d,]+', owners_str)
            if numbers:
                # Convert each number and take average
                numeric_values = []
                for num_str in numbers:
                    clean_num = int(num_str.replace(',', ''))
                    numeric_values.append(clean_num)
                
                if numeric_values:
                    return sum(numeric_values) / len(numeric_values)
        except:
            pass
        
        return 0
    
    def get_popular_games_in_categories(self, count=100):
        """Get 100 popular games across diverse categories, excluding Counter-Strike"""
        games_list = [
            # QUERY GAMES
        1085660,  # Destiny 2
        413150,   # Stardew Valley  
        289070,   # Sid Meier's Civilization VI

        570,      # Dota 2
        578080,   # PUBG: BATTLEGROUNDS
        1172470,  # Apex Legends
        3240220,  # Grand Theft Auto V Enhanced
        238960,   # Path of Exile
        230410,   # Warframe
        444200,   # World of Tanks Blitz
        444090,   # Paladins
        611670,   # Elder Scrolls V: Skyrim
        2221490,  # Tom Clancy's The Division 2
        397540,   # Borderlands 3
        49520,    # Borderlands 2
        552990,   # Wolrd of Warships
        236390,   # War Thunder
        381210,   # Dead by Daylight
        552920,   # Sailaway
        377160,   # Fallout 4
        489830,   # The Elder Scrolls Online
        892970,   # Valheim
        105600,   # Terraria
        255710,   # Cities: Skylines
        220200,   # Kerbal Space Program
        367520,   # Hollow Knight
        588650,   # Dead Cells
        648800,   # Raft
        322330,   # Don't Starve Together
        304930,   # Unturned
        252490,   # Rust
        281990,   # Stellaris
        244850,   # Space Engineers
        359320,   # Elite Dangerous
        227300,   # Euro Truck Simulator 2
        275850,   # No Man's Sky
        782330,   # DOOM Eternal
        394360,   # Hearts of Iron IV
        42910,    # Magica
        594570,   # Total War: THREE KINGDOMS
        1145360,  # Hades
        1244460,  # Jurassic World Evolution 2
        292030,   # The Witcher 3: Wild Hunt
        374320,   # DARK SOULS III
        1245620,  # ELDEN RING
        814380,   # Sekiro: Shadows Die Twice
        391540,   # Undertale
        233450,   # Prison Architect
        304390,   # For Honor
        250900,   # The Binding Of Issac
        242760,   # The Forest
        252950,   # Rocket League
        359550,   # Tom Clancy's Rainbow Six Siege
        346110,   # ARK: Survival Evolved
        440900,   # Conan Exiles
        4000,     # Garry's Mod
        387990,   # Scrap Mechanic
        1222670,  # Sims 4
        739630,   # Phasmophobia
        1142710,  # Warhammer 3
        291650,   # Pillars of Enternity
        383870,   # Firewatch
        108600,   # Project Zomboid
        1326470,  # Sons of the Forest
        1817230,  # Hi-Fi Rush
        1938010,  # Wild Hearts
        218620,   # PAYDAY 2
        1623660,  # MIR4
        1888930,  # The Last of Us Part 1
        1174180, # Red Dead Redemption 2
        1145350, # Hades 2
        1091500, # Cyberpunk 2077
        3354750, # Skate
        2142790, # Field of Mistria
        2883280, # Dog Brew
        3177920, # Pumpkin Panic
        673950, # Farm Together
        2720950, # Grunn
        3167020, # Escape from Duckov
        2767030, # Marvel Rivals
        2461280, # Lessaria
        3809900, # Habbo Hotel: Origins
        1328670, # Mass Effect Legendary Edition
        2300120, # Painkiller
        1830320, # Lord of Ravage
        4007340, # SkinFreak
        2159900, # Decks of Damned
        3352310, # Spookey Express
        3724310, # Play Town 3 
        3092200, # Me, You, Kaiju
        3976260, # Peak Up
        2246340, # Monster Hunter Wilds
        1151340, # Fallout 76
        22380, # Fallout New Vegas
        457140, # Oxygen Not Included
        1343400, # Runescape
        264710, # Subnautica
        2325290, # Sky, Children of Light
        208650, # Batman: Arkham Knight
        1426210, # It Takes Two
        ]
        
        # Remove Counter-Strike (730) if it exists and any duplicates
        games_list = [app_id for app_id in games_list if app_id != 730]
        games_list = list(set(games_list))
        
        return games_list[:count]
    
    def clean_genre_text(self, genre_text):
        """Clean genre text to handle language variations"""
        if not genre_text:
            return ""
        
        # Common genre translations/mappings
        genre_mappings = {
            'アクション': 'Action',
            'アドベンチャー': 'Adventure',
            'ロールプレイング': 'RPG',
            'ストラテジー': 'Strategy',
            'カジュアル': 'Casual',
            'インディー': 'Indie',
            'シミュレーション': 'Simulation',
            'スポーツ': 'Sports',
            'レーシング': 'Racing',
            'メッセ': 'Massively Multiplayer'
        }
        
        # If it's a known non-English genre, map it
        if genre_text in genre_mappings:
            return genre_mappings[genre_text]
        
        # Otherwise return as-is (most are already in English)
        return genre_text
    
    def process_game_data(self, app_id, steam_data, steamspy_data=None):
        """Process and extract features from game data"""
        try:
            name = steam_data.get('name', 'Unknown')
            
            # Extract categories
            categories = [category['description'] for category in steam_data.get('categories', [])]
            
            # Extract genres and clean them
            raw_genres = [genre['description'] for genre in steam_data.get('genres', [])]
            genres = [self.clean_genre_text(genre) for genre in raw_genres]
            
            game_data = {
                'app_id': app_id,
                'name': name,
                'genres': genres,
                'categories': categories,
                'price': float(steam_data.get('price_overview', {}).get('final', 0) / 100),
                'is_free': steam_data.get('is_free', False),
            }
            
            self.games_data.append(game_data)
            self.game_id_map[app_id] = name
            
            print(f"  ✓ Processed: {name}")
            if genres:
                print(f"    Genres: {', '.join(genres)}")
            if categories:
                print(f"    Categories: {', '.join(categories[:3])}")
            return True
            
        except Exception as e:
            print(f"  ✗ Error processing app {app_id}: {e}")
            return False
    
    def fetch_games_data(self):
        """Fetch data for query games and similar games"""
        print("Fetching game data from Steam API...")
        
        # Get expanded list of 100 games (excluding Counter-Strike)
        all_app_ids = self.get_popular_games_in_categories(100)
        
        print(f"Targeting {len(all_app_ids)} games for comprehensive analysis")
        print(f"✓ Query games: Destiny 2 (FPS), Stardew Valley (Farming Sim), Civilization VI (Strategy)")
        print(f"✓ Excluding Counter-Strike (730)")
        print(f"✓ Focusing on GENRES (highest weight) and CATEGORIES (secondary weight)")
        
        print(f"\nFetching details for {len(all_app_ids)} games...")
        print("This may take 5-10 minutes due to API rate limits...")
        
        successful_fetches = 0
        for i, app_id in enumerate(all_app_ids):
            print(f"\n[{i+1}/{len(all_app_ids)}] Fetching AppID: {app_id}")
            
            # Get Steam store data
            steam_data = self.get_app_details(app_id)
            if not steam_data:
                print(f"  ✗ Failed to fetch Steam data for {app_id}")
                continue
            
            # Process the data (no longer need SteamSpy data)
            if self.process_game_data(app_id, steam_data):
                successful_fetches += 1
            
            # Rate limiting - be nice to the API
            time.sleep(0.3)
        
        print(f"\n✅ Successfully fetched {successful_fetches} out of {len(all_app_ids)} games")
        
        # Show what we got
        query_app_ids = {
            'Destiny 2': 1085660,
            'Stardew Valley': 413150,
            'Civilization VI': 289070
        }
        
        query_games_found = []
        for name, app_id in query_app_ids.items():
            if app_id in self.game_id_map:
                query_games_found.append(name)
        
        print(f"Query games found: {query_games_found}")
        return successful_fetches > 0
    
    def compute_similarity(self):
        """Compute similarity between games using ONLY genres and categories"""
        if not self.games_data:
            print("No game data available!")
            return None
        
        print(f"\nComputing similarity for {len(self.games_data)} games...")
        print("Using ONLY genres (primary weight) and categories (secondary weight)")
        
        # Create separate feature sets with different weights
        genre_features = [' '.join(game['genres']) for game in self.games_data]
        category_features = [' '.join(game['categories']) for game in self.games_data]
        
        # TF-IDF for genres (PRIMARY WEIGHT - 1.5x)
        print("  Vectorizing GENRES (1.5x weight)...")
        genre_vectorizer = TfidfVectorizer(max_features=100, stop_words='english', min_df=1)
        genre_matrix = genre_vectorizer.fit_transform(genre_features)
        
        # TF-IDF for categories (SECONDARY WEIGHT - 1.2x)
        print("  Vectorizing CATEGORIES (1.2x weight)...")
        category_vectorizer = TfidfVectorizer(max_features=100, stop_words='english', min_df=1)
        category_matrix = category_vectorizer.fit_transform(category_features)
        
        # Apply weights: Genres 1.5x, Categories 1.2x (even more balanced)
        weighted_genre_matrix = genre_matrix * 1.5  # Genres have 1.5x importance
        weighted_category_matrix = category_matrix * 1.2  # Categories have 1.2x importance
        
        # Show which features are being used
        genre_feature_names = genre_vectorizer.get_feature_names_out()
        category_feature_names = category_vectorizer.get_feature_names_out()
        
        print(f"  Genre features: {len(genre_feature_names)} terms")
        print(f"  Category features: {len(category_feature_names)} terms")
        print(f"  Top genre features: {', '.join(genre_feature_names[:10])}")
        print(f"  Top category features: {', '.join(category_feature_names[:10])}")
        
        # Combine weighted features
        print("  Combining weighted features...")
        combined_matrix = hstack([weighted_genre_matrix, weighted_category_matrix])
        
        # Compute cosine similarity
        print("  Computing cosine similarity...")
        similarity_matrix = cosine_similarity(combined_matrix)
        
        # Create similarity DataFrame
        app_ids = [game['app_id'] for game in self.games_data]
        similarity_df = pd.DataFrame(similarity_matrix, index=app_ids, columns=app_ids)
        
        print("✅ Similarity computation complete!")
        print("   Genres have 1.5x weight, Categories have 1.2x weight")
        print("   Balanced approach - genres lead but categories contribute significantly")
        return similarity_df
    
    def find_top_similar(self, similarity_df, top_n=10):
        """Find top similar games for each query"""
        query_app_ids = {
            'Destiny 2': 1085660,
            'Stardew Valley': 413150,
            'Civilization VI': 289070
        }
        
        results = {}
        
        print("\n" + "="*60)
        print("TOP 10 MOST SIMILAR GAMES")
        print("="*60)
        print(f"Based on analysis of {len(self.games_data)} games")
        print("Query Games: Destiny 2 (FPS), Stardew Valley (Farming), Civilization VI (Strategy)")
        print("SIMILARITY BASED ON: GENRES (3x weight) + CATEGORIES (1x weight)")
        
        for query_name, app_id in query_app_ids.items():
            if app_id not in similarity_df.index:
                print(f"✗ {query_name} not found in similarity matrix")
                continue
                
            # Get similarities and sort
            similarities = similarity_df[app_id]
            similar_games = [(other_id, score) for other_id, score in similarities.items() 
                           if other_id != app_id and not np.isnan(score)]
            similar_games.sort(key=lambda x: x[1], reverse=True)
            
            # Get top N
            top_similar = similar_games[:top_n]
            results[query_name] = top_similar
            
            print(f"\n--- Most similar to {query_name} ---")
            query_game = next((game for game in self.games_data if game['app_id'] == app_id), None)
            if query_game:
                print(f"GENRES: {', '.join(query_game['genres'])}")
                print(f"CATEGORIES: {', '.join(query_game['categories'])}")
            
            for i, (similar_id, score) in enumerate(top_similar, 1):
                similar_name = self.game_id_map.get(similar_id, "Unknown")
                similar_game = next((game for game in self.games_data if game['app_id'] == similar_id), None)
                
                if similar_game:
                    genres = ', '.join(similar_game['genres'])
                    categories = ', '.join(similar_game['categories'][:3])
                    price = "Free" if similar_game['is_free'] else f"${similar_game['price']}"
                    print(f"{i:2d}. {similar_name:<35} similarity: {score:.4f}")
                    print(f"     Genres: {genres}")
                    print(f"     Categories: {categories}")
                else:
                    print(f"{i:2d}. {similar_name:<35} similarity: {score:.4f}")
        
        return results
    
    def create_visualization(self, results):
        """Create visualization of results"""
        print("\nCreating visualization...")
        
        plt.figure(figsize=(18, 14))
        
        # Prepare data for visualization
        heat_labels = []
        heat_scores = []
        query_labels = []
        game_genres = []
        
        for query_name in ['Destiny 2', 'Stardew Valley', 'Civilization VI']:
            if query_name in results:
                top_5 = results[query_name][:5]
                for similar_id, similarity in top_5:
                    similar_name = self.game_id_map.get(similar_id, "Unknown")
                    similar_game = next((game for game in self.games_data if game['app_id'] == similar_id), None)
                    
                    heat_labels.append(similar_name)
                    heat_scores.append(similarity)
                    query_labels.append(query_name)
                    
                    if similar_game:
                        genres = f"{', '.join(similar_game['genres'][:2])}"
                        game_genres.append(genres)
                    else:
                        game_genres.append("")
        
        # Create horizontal bar plot
        y_pos = np.arange(len(heat_labels))
        colors = plt.cm.Set3(np.linspace(0, 1, 3))
        color_map = {
            'Destiny 2': colors[0],
            'Stardew Valley': colors[1],
            'Civilization VI': colors[2]
        }
        
        plt.barh(y_pos, heat_scores, color=[color_map[q] for q in query_labels], alpha=0.8, height=0.7)
        plt.yticks(y_pos, heat_labels, fontsize=9)
        plt.xlabel('Cosine Similarity Score', fontsize=12)
        plt.title(f'Top 5 Most Similar Games\n(Genres 1.5x Weight + Categories 1.2x Weight)', fontsize=16, pad=20)
        
        # Add similarity scores and genres
        for i, (score, query, genres) in enumerate(zip(heat_scores, query_labels, game_genres)):
            plt.text(score + 0.005, i, f"{query} | {score:.3f}", va='center', fontsize=8)
            if genres:
                plt.text(0.02, i, genres, va='center', fontsize=7, alpha=0.7, 
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
        
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig('steam_genre_focused_similarity.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Visualization saved as 'steam_genre_focused_similarity.png'")

# --- Main execution ---
def main():
    analyzer = SteamGameSimilarity()
    
    print("🚀 Steam Game Similarity Analysis - Genre-Focused")
    print("=" * 50)
    print("Diverse Query Games: Destiny 2 (FPS), Stardew Valley (Farming), Civilization VI (Strategy)")
    print("Comprehensive analysis of 100 popular Steam games")
    print("SIMILARITY BASED SOLELY ON:")
    print("  - GENRES (1.5x weight - Highest importance)")
    print("  - CATEGORIES (1.2x weight - Secondary importance)")
    print("Excluding Counter-Strike (730)")
    
    # Fetch data from Steam API
    success = analyzer.fetch_games_data()
    
    if not success or len(analyzer.games_data) < 20:
        print("❌ Not enough games fetched. Please check your internet connection.")
        return
    
    # Compute similarities
    similarity_df = analyzer.compute_similarity()
    
    if similarity_df is not None:
        # Find top similar games
        results = analyzer.find_top_similar(similarity_df)
        
        # Create visualization
        analyzer.create_visualization(results)
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE!")
        print("="*60)
        print(f"✅ Processed {len(analyzer.games_data)} games from Steam API")
        # Show genre statistics
        genres_count = {}
        categories_count = {}
        for game in analyzer.games_data:
            for genre in game['genres']:
                genres_count[genre] = genres_count.get(genre, 0) + 1
            for category in game['categories']:
                categories_count[category] = categories_count.get(category, 0) + 1
        
        print(f"\nGenre Distribution:")
        print(f"  Total unique genres: {len(genres_count)}")
        print(f"  Top 10 most common genres:")
        for genre, count in sorted(genres_count.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"    - {genre}: {count} games")
            
        print(f"\nCategory Distribution:")
        print(f"  Total unique categories: {len(categories_count)}")
        print(f"  Top 10 most common categories:")
        for category, count in sorted(categories_count.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"    - {category}: {count} games")
        
    else:
        print("❌ Failed to compute similarities")

if __name__ == "__main__":
    main()