import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RAW = [
("The Dark Knight",2008,"Action|Crime|Drama",9.0,"batman joker gotham vigilante chaos"),
("Inception",2010,"Action|Sci-Fi|Thriller",8.8,"dream heist subconscious mind reality"),
("Interstellar",2014,"Adventure|Drama|Sci-Fi",8.7,"space wormhole time father survival"),
("The Matrix",1999,"Action|Sci-Fi",8.7,"simulation hacker reality machines rebellion"),
("Avengers: Endgame",2019,"Action|Adventure|Sci-Fi",8.4,"superheroes time sacrifice war team"),
("Iron Man",2008,"Action|Adventure|Sci-Fi",7.9,"billionaire suit technology hero engineer"),
("Mad Max: Fury Road",2015,"Action|Adventure|Sci-Fi",8.1,"desert chase survival road rebellion"),
("John Wick",2014,"Action|Crime|Thriller",7.4,"assassin revenge underworld dog hitman"),
("Gladiator",2000,"Action|Adventure|Drama",8.5,"rome arena revenge empire general"),
("Casino Royale",2006,"Action|Adventure|Thriller",8.0,"spy agent poker mission betrayal"),
("The Godfather",1972,"Crime|Drama",9.2,"mafia family power loyalty betrayal"),
("Pulp Fiction",1994,"Crime|Drama",8.9,"gangsters hitman briefcase violence stories"),
("Goodfellas",1990,"Biography|Crime|Drama",8.7,"mafia gangster rise betrayal loyalty"),
("Se7en",1995,"Crime|Mystery|Thriller",8.6,"detective serial killer sins investigation"),
("The Silence of the Lambs",1991,"Crime|Drama|Thriller",8.6,"fbi cannibal serial killer investigation"),
("Shutter Island",2010,"Mystery|Thriller",8.2,"asylum detective island mind investigation"),
("Gone Girl",2014,"Drama|Mystery|Thriller",8.1,"marriage disappearance media secrets investigation"),
("Parasite",2019,"Comedy|Drama|Thriller",8.5,"class family con wealth poverty"),
("Joker",2019,"Crime|Drama|Thriller",8.4,"clown mental illness society chaos gotham"),
("Forrest Gump",1994,"Drama|Romance",8.8,"life love history friendship journey"),
("Titanic",1997,"Drama|Romance",7.9,"ship love tragedy ocean class"),
("The Notebook",2004,"Drama|Romance",7.8,"love memory letters summer couple"),
("La La Land",2016,"Comedy|Drama|Music",8.0,"jazz dreams love actress musician"),
("Whiplash",2014,"Drama|Music",8.5,"drummer obsession teacher ambition jazz"),
("The Pursuit of Happyness",2006,"Biography|Drama",8.0,"father poverty career perseverance son"),
("A Beautiful Mind",2001,"Biography|Drama",8.2,"mathematician genius mind illness love"),
("The Social Network",2010,"Biography|Drama",7.8,"facebook startup genius betrayal college"),
("Schindler's List",1993,"Biography|Drama|History",9.0,"holocaust war survival rescue history"),
("Saving Private Ryan",1998,"Drama|War",8.6,"ww2 soldiers mission sacrifice war"),
("Dunkirk",2017,"Action|Drama|War",7.8,"ww2 evacuation survival war beach"),
("1917",2019,"Drama|War",8.3,"ww1 trench mission soldiers war"),
("Toy Story",1995,"Animation|Adventure|Comedy",8.3,"toys friendship child adventure cowboy"),
("Finding Nemo",2003,"Animation|Adventure|Comedy",8.2,"fish ocean father search friendship"),
("The Lion King",1994,"Animation|Adventure|Drama",8.5,"lion king father revenge savannah"),
("Spirited Away",2001,"Animation|Adventure|Fantasy",8.6,"spirits girl bathhouse magic journey"),
("Coco",2017,"Animation|Adventure|Family",8.4,"music family afterlife guitar tradition"),
("Up",2009,"Animation|Adventure|Comedy",8.3,"old man balloons adventure friendship loss"),
("Shrek",2001,"Animation|Adventure|Comedy",7.9,"ogre fairy tale donkey princess friendship"),
("Harry Potter and the Sorcerer's Stone",2001,"Adventure|Family|Fantasy",7.6,"wizard school magic friendship boy"),
("The Lord of the Rings: The Fellowship of the Ring",2001,"Adventure|Drama|Fantasy",8.8,"ring quest wizard fellowship war"),
("Pirates of the Caribbean: The Curse of the Black Pearl",2003,"Action|Adventure|Fantasy",8.1,"pirates curse treasure sea captain"),
("Jurassic Park",1993,"Action|Adventure|Sci-Fi",8.2,"dinosaurs island park survival science"),
("Back to the Future",1985,"Adventure|Comedy|Sci-Fi",8.5,"time travel teenager car past family"),
("The Hangover",2009,"Comedy",7.7,"bachelor party las vegas friends chaos"),
("Superbad",2007,"Comedy",7.6,"teenagers party friendship high school"),
("The Grand Budapest Hotel",2014,"Adventure|Comedy|Crime",8.1,"hotel concierge theft friendship europe"),
("Get Out",2017,"Horror|Mystery|Thriller",7.7,"race family secrets hypnosis suburb"),
("A Quiet Place",2018,"Drama|Horror|Sci-Fi",7.5,"silence monsters family survival sound"),
("The Conjuring",2013,"Horror|Mystery|Thriller",7.5,"haunted house paranormal investigators family"),
("Alien",1979,"Horror|Sci-Fi",8.5,"spaceship creature crew survival space"),
("Blade Runner 2049",2017,"Drama|Mystery|Sci-Fi",8.0,"replicant future detective memory humanity"),
("The Prestige",2006,"Drama|Mystery|Sci-Fi",8.5,"magicians rivalry obsession illusion secrets"),
]

def load_movies():
    df = pd.DataFrame(RAW, columns=["title","year","genres","rating","keywords"])
    df["genre_list"] = df["genres"].str.split("|")
    df["text"] = (df["genres"].str.replace("|"," ").str.replace("-","")+" ")*3 + df["keywords"]
    return df

class Recommender:
    def __init__(self):
        self.df = load_movies()
        self.vec = TfidfVectorizer()
        self.X = self.vec.fit_transform(self.df["text"])
        self.sim = cosine_similarity(self.X)
        self.terms = np.array(self.vec.get_feature_names_out())

    def recommend(self, liked, k=8, genres=None, min_rating=0.0):
        idx = [self.df.index[self.df.title == t][0] for t in liked]
        profile = np.asarray(self.X[idx].mean(axis=0))
        scores = cosine_similarity(profile, self.X).ravel()
        scores[idx] = -1
        out = self.df.copy()
        out["score"] = scores
        out = out[out["rating"] >= min_rating]
        if genres:
            out = out[out["genre_list"].apply(lambda g: any(x in g for x in genres))]
        out = out.sort_values("score", ascending=False).head(k)
        out["why"] = [self.explain(liked, i) for i in out.index]
        return out

    def explain(self, liked, i):
        mine = set(self.df.loc[i, "genre_list"])
        kw = set(self.df.loc[i, "keywords"].split())
        shared_g, shared_k = set(), set()
        for t in liked:
            j = self.df.index[self.df.title == t][0]
            shared_g |= mine & set(self.df.loc[j, "genre_list"])
            shared_k |= kw & set(self.df.loc[j, "keywords"].split())
        parts = []
        if shared_g: parts.append("Genres: " + ", ".join(sorted(shared_g)))
        if shared_k: parts.append("Themes: " + ", ".join(sorted(shared_k)))
        return " | ".join(parts) if parts else "Similar overall style"

    def precision_at_k(self, k=5):
        hits = []
        for i in range(len(self.df)):
            order = np.argsort(-self.sim[i])
            order = [j for j in order if j != i][:k]
            g = set(self.df.loc[i, "genre_list"])
            rel = [len(g & set(self.df.loc[j, "genre_list"])) >= 2 or len(g) == 1 and g <= set(self.df.loc[j, "genre_list"]) for j in order]
            hits.append(np.mean(rel))
        return float(np.mean(hits))
