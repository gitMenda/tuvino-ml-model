# Tuvino Machine Learning Model
## Two Tower Model
The Two Tower model is a machine learning architecture for large scale recommendation systems, built to efficiently retrieve relevant features from large catalogs of information. 
### Foundations
The core characteristic that distinguishes the Two Tower model is, well, its 'Two Tower' architecture design. 

This model presents two separate embedding flows, one for the *Users* information and one for the *Items* information. The model learns the most relevant features of both the users and the items via separate embedding processes. 

Once the model knows the embedding for a user and for an item, it can compute its similarity score very quickly via a very simple function like a dot product or cosine similarity. This makes it very inference-light, providing fast predictions, ideal for our application. 

In a nutshell, the Two Tower model provides a training-heavy, inference-light, deep learning approach that considers both content and collaborative filtering information to provide strong and powerful recommendations for large and complex datasets at a fast speed. 

![](https://cdn.prod.website-files.com/6696d42284cfe85e5e20165b/681e3997c1e4086086b663c9_TwoTower-inling%20graphic.jpg)
### The Two Towers
At its heart, the two-tower model separates the computation for users and items into two distinct neural networks – the "towers."

**1. The User Tower:** This network takes various user-related inputs (in our context, the user preferencies are currently defined as a set of metrics derived from the user ratings, like rating_avg, rating_count, rating_avg per wine type, weighted average ratings per different wine features, etc. -and could later include information about the user onboarding preferences-) and processes them through layers (embedding layers, MLPs, RNNs, etc.) to output a single vector: the *user embedding u*. This vector represents the user's preferences and characteristics in a dense, low-dimensional space. 
**2. The Items Tower:** Similarly, this network takes item-related inputs (in our context, the features in the dataset + a few extra features derived from that information) and processes them through its own set of layers to output an *item embedding v*. This vector represents the item's properties in the same embedding space.

**Scoring in the Embedding Space:** The magic happens when we need to predict the affinity between a user u and an item v. Instead of feeding all features into one giant network, the two-tower model calculates the score directly from the pre-computed embeddings, typically using a simple similarity function like the dot product or cosine similarity.

### Scoring and finding the best recommendations

Although we have two separate neural networks for item embeddings and user embeddings, the real differentiator of this architecture is that these networks are trained jointly end to end. This means that they are trained together to try to ensure that the embeddings are such that when we apply the similarity score between a user and a relevant item for that user, the value is high. 

Consequently, when we have one user and an item and want to get the similarity between them, we just need to compute the embeddings for each, and then apply the similarity function between the embedding vectors. In fact, we will generally have all the items embeddings pre-computed at all times and stored so that our only real overhead to consider in the inference process it to compute the user embedding, which is a relatively fast operation. 

However, a problem arises when we want to find the best recommendations for a user from the entire dataset of wines, where we have over 100K wines. Even if we have the wines embeddings precomputed, calculating a dot product over 100K times could be rather slow. To solve this, we apply an Approximate Nearest Neighbor algorithm. 

#### Approximate Nearest Neighbors (ANN)
Approximate Nearest Neighbors algorithms work like KNN algorithms but introduce an heuristic approach to massively reduce search times by not checking distances agains each and every pair, but maintaining generally good precision. We will still get really great and close to the real closest results but reducing the search times massively. 

One of the most known ANN algorithms is HNSW, which works by separating the entire vector space (and all the items vectors) into different layers. The first layer will contain only a small subset of the items, and we will scan that layer in search of the closest neighbor to our element that is present in that layer. Then we will go down to the second layer which has a larger subset of items, and we will scan only the neighbors of the closest neighbor found in layer 1. If we find an even closer neighbor, we will update the current closes neighbor to that. This process is repeated many times. HNSW scales logarithmically with the size of data instead of linearly. 

### Strengths and weaknesses
#### Strengths
* Quick inference: having a train-heavy but inference-light model makes the process of making predictions really quick and efficient. In our application, we do not care if training is heavy, but we want to allow users to get fast predictions and not have to wait 30 seconds or longer for a recommendation.
* Highly scalable: increasing the items (wines) dataset or the users dataset does not make the recommendation process take much longer. ANN helps search the closest matches in logarithmic time and with good precision. 
* Hybrid approach: Its hybrid approach that considers both content, items, and content-items relationships by training the embedding networks jointly allow it to capture relationships between users, ratings, and wines very well. The hybrid approach also allows it to work well in a cold start situation and with users with few or no ratings, as we can still construct its user embedding vector by using the user onboarding questions. 
* Deep learning: the deep neural networks of each tower allow the model to learn complex and deep relationships between the data, getting more powerful results. 
* Trivial learning of new user ratings: we can consider new ratings by a user by simply computing its user embedding vector each time the user asks for a recommendation, using the updated user information for this. We do not need to retrain anything and the item embeddings do not need to be recomputed since they do not depend on the ratings of users. 
#### Weaknesses
* Poorer performance for users with no ratings: even though we can use the user onboarding information to construct a first version of the user embedding vector, this vector will not capture as much information as it would for a user for many ratings. The model and its embedding networks will be trained with users with ratings and thus will learn to create the embeddings so that the dot product between the users embedding and the items embedding have high scores when they are strongly related, but because embeddings that the model trains on always contain information about the users ratings (avg_rating, etc.), the model might suffer or underperform when a user has few ratings. A pure *Collaborative Filtering* approach probably suits these users better. 
* Limited to latent relationships: the Two Tower model, even though it trains its two embedding neural networks jointly, cannot learn cross-feature relationships between the users and the items. This means that the model can learn how a user's taste relates to the behavior of each individual item feature (in its embedding). For example, the embedding might capture a relationship like ABV/acidity, or just ABV, or something more complex like ABV*Acidity + Body, or whatever, but because the only point at which the embeddings meet is at the similarity function (which is just a dot product), the model will only be able to relate user's taste with the value of each latent relationship/feature independently. This means that we are modeling our system to think:
    * User u likes wines with higher ABV
    * User u likes wines with higher ABV/Acidity
    * User u likes wines with lower ABV*Acidity + Body
    etc...

And thus will consider better recommendations those which have high ABV, high ABV/Acidity, and lower ABV*Acidity + Body. But this oversimplifies the behavior of a users taste, because we are assuming that increasing the ABV of a wine will always result in a better recommendation for a user, and that is not necessarilly the case. The user may like wines with higher ABV on average (that's why the model learned that latent relationship), but maybe when we consider ABV and the wine type, this is not true. Maybe when the user wants a white wine, they prefer them with lower ABV, but because most wines are not white, we simplify the relationship between the user and ABV as: the user likes higher ABVs.






