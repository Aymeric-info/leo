### Présentation du projet : Bras robotique peintre de caricatures

#### Objectif

Développer un bras robotique autonome capable de peindre physiquement la caricature d'une personne à partir d'une simple photo, en apprenant lui-même à manier le pinceau par apprentissage par renforcement (RL) plutôt qu'en exécutant des trajectoires géométriques préprogrammées.

#### L'approche en 3 briques

Le système repose sur une architecture hiérarchique qui sépare l'intention artistique, la stratégie de dessin et le geste moteur :

1. **Traduction artistique (Photo $\to$ Modèle peint) :**
Un modèle génératif transforme le portrait photo en une caricature stylisée et épurée, adaptée aux contraintes physiques d'un vrai pinceau (épaisseur de trait, aplats, contraste).
2. **Planification visuelle (Le « Cerveau ») :**
Plutôt que de penser en coordonnées mathématiques, un planificateur haut niveau observe l'état actuel de la toile et l'image finale visée pour décider, étape par étape, de la forme du prochain coup de pinceau à déposer.
3. **Contrôle moteur par RL (La « Main ») :**
Une politique d'apprentissage par renforcement bas niveau traduit ce coup de pinceau cible en commandes moteurs pour le bras. Le robot apprend par essai-erreur à gérer son angle, sa vitesse et la pression des poils sur la toile pour reproduire fidèlement la trace demandée.

L'entraînement s'effectue massivement en parallèle dans le simulateur physique **NVIDIA Isaac Lab**.