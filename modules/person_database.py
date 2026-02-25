import sqlite3
import numpy as np
from typing import List

class PersonDatabase:
    def __init__(self, args):
        self.db_path = args.db_path

    def log(self, message):
        print(f"[PersonDatabase] {message}")

    def _normalize_vector(self, vector: List[float]) -> List[float]:
        if isinstance(vector, list):
            vector = np.array(vector, dtype=np.float32)
        flat_vector = vector.flatten()
        norm = np.linalg.norm(flat_vector)
        if norm > 0:
            return flat_vector / norm
        else:
            self.log("Warning: Zero-length feature vector, cannot normalize")
            return flat_vector

    def init_database(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS persons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                feature_vector BLOB,
                last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP)
        ''')
        conn.commit()
        conn.close()
        self.log("Database initialized")

    def store_person(self, feature_vector):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        feature_vector_blob = feature_vector.tobytes()
        cursor.execute('''
        INSERT INTO persons (feature_vector) VALUES (?)
        ''', (feature_vector_blob,))
        conn.commit()
        conn.close()
        self.log("Person stored in database")

    def get_all_persons(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT id, feature_vector FROM persons')
        rows = cursor.fetchall()

        persons = []
        for row in rows:
            person = {
                'id': row[0],
                'feature_vector': np.frombuffer((row[1]) if row[1] else b'', dtype=np.float32)
            }
            persons.append(person)
        conn.close()
        return persons
    

    def find_matching_person(self, feature_vector, threshold=0.75):
        query_vector = self._normalize_vector(feature_vector)
        persons = self.get_all_persons()
        for person in persons:
            person_vector = self._normalize_vector(person['feature_vector'])
            similarity = np.dot(query_vector, person_vector)
            if similarity > threshold:
                return person
        return None