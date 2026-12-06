# Documentation technique — Call Me Maybe

> Guide de compréhension du projet, de son architecture, de son exécution et de sa défense pendant l'évaluation.
>
> Cette documentation décrit l'implémentation présente dans la branche `fix/regex-generation`. Elle doit être mise à jour si l'architecture ou les fonctionnalités évoluent.

## 1. Présentation générale

**Call Me Maybe** transforme une demande écrite en langage naturel en un appel de fonction structuré au format JSON. Le programme s'appuie sur un petit modèle de langage local (Qwen/Qwen3-0.6B par défaut), sur une liste de fonctions chargée au démarrage et sur un mécanisme de *constrained decoding*.

Le principe essentiel est que le modèle choisit la fonction et génère les valeurs, tandis que le programme limite les tokens autorisés à chaque étape. Le résultat est ensuite contrôlé et normalisé avant d'être enregistré.

### Objectifs techniques

- Charger les fonctions disponibles depuis un fichier JSON, sans coder leurs noms dans l'algorithme.
- Faire sélectionner une fonction par le modèle.
- Générer les paramètres en respectant leur type et la syntaxe JSON.
- Valider les données et normaliser les valeurs numériques.
- Enregistrer progressivement les résultats dans un fichier JSON.
- Fournir des messages d'erreur compréhensibles et des outils de test et de vérification statique.

## 2. Arborescence et rôle des fichiers

### Racine du dépôt

| Fichier / dossier | Rôle |
|---|---|
| `pyproject.toml` | Métadonnées du paquet, version minimale de Python, dépendances, commande installée et configuration du workspace uv. |
| `uv.lock` | Verrouille les versions résolues des dépendances pour rendre les installations reproductibles. |
| `Makefile` | Regroupe les commandes d'installation, d'exécution, de débogage, de tests, de lint et de nettoyage. |
| `Makefile.backup` | Copie de sauvegarde de l'ancien Makefile ; ce fichier n'est pas utilisé par les commandes Make. |
| `mypy.ini` | Configure Mypy, notamment les chemins d'importation et l'exclusion du code du SDK fourni. |
| `README.md` | Présentation du projet, instructions d'installation et d'utilisation, explication de l'algorithme et informations destinées aux lecteurs du dépôt. |
| `docs.md` | Présent document : explication technique détaillée et préparation à l'évaluation. |
| `.gitignore` | Évite de versionner les fichiers temporaires, caches, environnements virtuels et secrets locaux. |
| `.env.example` | Exemple de variable d'environnement nécessaire si le téléchargement du modèle requiert un jeton Hugging Face. |
| `assets/` | Ressources graphiques utilisées par la documentation du projet, notamment la bannière du README. |
| `data/input/` | Fichiers JSON de définitions de fonctions et de prompts de test fournis/configurés pour l'exécution. |
| `data/output/` | Emplacement du JSON de résultats généré par défaut. |
| `llm_sdk/` | SDK fourni pour charger le modèle et obtenir ses logits et les chemins de ses fichiers de tokenizer. Ce code est une dépendance du projet, pas le cœur de notre implémentation. |
| `src/call_me_maybe/` | Code source principal de l'application et tests associés. |

### Modules de production : `src/call_me_maybe/`

#### `__init__.py`
Expose la fonction `main()` comme point d'entrée du paquet. Le script déclaré dans `pyproject.toml` appelle `call_me_maybe:main`. Le traitement de l'interruption clavier est également prévu lors de l'exécution du module principal : le programme affiche un message et termine avec le code 130.

#### `main.py`
C'est le coordinateur du pipeline. Il relie le modèle, le schéma, le tokenizer, les contraintes, la génération des paramètres et l'écriture du résultat.

Fonctions principales :

- `colorize_json(response)` : colore les clés, chaînes, nombres, booléens, valeurs nulles et signes de ponctuation dans l'affichage terminal.
- `load_prompts(path)` : charge le fichier d'entrée et valide chaque élément avec le modèle Pydantic `TestInput`.
- `_get_tokens_by_text(...)` : petite fonction relais vers l'index de tokens de `TokenConstraints`.
- `identify_function(...)` : demande au modèle de choisir une fonction. À chaque étape, seuls les tokens prolongeant un nom de fonction autorisé sont considérés.
- `identify_function_and_parameters(...)` : combine la sélection du nom et la récupération de ses paramètres depuis le schéma.
- `extract_numeric_values(prompt)` : extrait des nombres écrits en chiffres et normalise leur représentation textuelle.
- `parse_number_word_group(words)` : convertit un groupe de nombres anglais écrits en lettres en entier.
- `extract_numeric_arguments(prompt)` : récupère les valeurs numériques en chiffres ou en mots, dans l'ordre de la demande.
- `prepare_parameter_context(...)` : initialise le décodeur JSON avec le préfixe correspondant au paramètre à générer.
- `extract_explicit_replacement(prompt)` : repère une valeur de remplacement explicitement formulée dans la demande.
- `extract_quoted_texts(prompt)` : extrait les segments de texte entre guillemets.
- `extract_repeated_word_target(...)` : reconnaît certains motifs répétitifs correspondant à une cible de mot.
- `extract_repeated_regex_alternative(pattern)` : détecte une alternative répétée dans une expression régulière.
- `simplify_redundant_regex(pattern, prompt)` : simplifie certains motifs redondants en tenant compte du texte source.
- `normalize_regex_parameter(value, prompt, ...)` : normalise les paramètres de type motif/regex vers une notation JavaScript `/pattern/flags`, en tenant compte du contexte.
- `generate_number_parameter(...)` : génère un paramètre numérique avec les contraintes du décodeur et, lorsque c'est possible, la valeur numérique explicite de la demande.
- `generate_string_parameter(...)` : génère une chaîne en tenant compte de la description de fonction, de la description du paramètre et des paramètres déjà générés.
- `generate_parameters(...)` : parcourt les paramètres de la fonction sélectionnée et appelle le générateur adapté à chaque type actuellement pris en charge.
- `save_results(results, output_path)` : écrit les résultats dans un fichier temporaire puis remplace le fichier final, afin d'éviter de laisser un JSON partiellement écrit.
- `main()` : lit les arguments, charge les définitions et les prompts, initialise le modèle et les contraintes, exécute chaque prompt, normalise les paramètres et sauvegarde les résultats.

Les fonctions auxiliaires d'extraction et de normalisation ne remplacent pas le modèle pour choisir la fonction : la sélection du nom de fonction reste effectuée par génération contrainte du modèle.

#### `function_schema.py`
Contient la classe `FunctionSchema`.

Responsabilités :
- Charger les définitions JSON avec `load_json_file()`.
- Valider chaque définition avec Pydantic.
- Construire des index par nom de fonction.
- Retourner les noms, descriptions et paramètres dans l'ordre du schéma.
- Vérifier qu'il ne manque aucun paramètre et qu'aucun paramètre inconnu n'a été ajouté.
- Normaliser les types : `number` en flottant, `int`/`integer` en entier, et vérifier les chaînes, booléens, tableaux et objets.
- Refuser les nombres non finis.
- Arrondir les entiers avec `Decimal` et `ROUND_HALF_UP` : 26.5 devient 27 et -26.5 devient -27.

#### `models.py`
Définit les modèles Pydantic qui décrivent les données :

- `ParameterType` : ensemble des types déclarés autorisés (`string`, `number`, `int`, `integer`, `boolean`, `array`, `object`).
- `ParameterDefinition` : type et description facultative d'un paramètre.
- `ReturnDefinition` : type de retour annoncé par une fonction.
- `FunctionDefinition` : nom, description, paramètres et type de retour d'une fonction. `extra="forbid"` interdit les champs supplémentaires.
- `TestInput` : représente un prompt d'entrée et interdit également les champs supplémentaires.
- `FunctionCallResult` : représente le prompt, le nom de fonction choisi et les paramètres normalisés.

La présence d'un type dans `ParameterType` et dans la normalisation ne signifie pas nécessairement que le générateur sait déjà produire ce type.

#### `parsing.py`
Centralise la lecture des arguments de ligne de commande et les validations de chemins.

- `validate_json_output(path)` : impose l'extension `.json` au fichier de sortie.
- `parse_args(argv)` : configure les options de ligne de commande : définitions de fonctions, fichier d'entrée, fichier de sortie, modèle et mode verbeux. L'ancien alias `--functions_definition` reste accepté.
- `load_json_file(path, description)` : vérifie l'extension, l'existence et la nature du fichier, lit en UTF-8 et transforme les erreurs de lecture ou de syntaxe JSON en erreurs explicites.

#### `token_constraints.py`
Contient la classe `TokenConstraints`, qui relie le schéma de fonction, le tokenizer et le décodeur JSON.

Ses méthodes construisent des index de vocabulaire, encodent les noms de fonctions, identifient les tokens pouvant commencer ou poursuivre un nom, suivent la fonction et le paramètre actifs, et déterminent les tokens autorisés selon l'état JSON et le type du paramètre. La classe conserve également des informations de contexte et des caches pour éviter de recalculer constamment le texte des tokens.

C'est le composant central du *constrained decoding* : il empêche le modèle de choisir un token qui rendrait la sortie invalide ou incompatible avec le schéma courant.

#### `json_decoder.py`
Contient `JSONDecoder`, un parseur incrémental. Il reçoit les caractères générés, un par un, et maintient un état de parsing. Il contrôle notamment les objets, les clés, les deux-points, les virgules, les chaînes, les échappements, les séquences Unicode et les nombres (signe, partie entière, fraction et exposant).

Le décodeur accepte les tokens contenant plusieurs caractères en les parcourant caractère par caractère. Il peut ainsi rejeter une séquence invalide avant que la génération complète soit terminée.

#### `json_state.py`
Définit l'énumération `JSONState`. Chaque valeur représente une étape possible de la lecture JSON : début, attente d'une clé, contenu de clé, attente d'une valeur, contenu de chaîne ou de nombre, séparateur, fin, et états intermédiaires de validation numérique. Le décodeur et les contraintes utilisent ces états pour prendre leurs décisions.

#### `json_context.py`
Contient `JSONContext`, qui conserve le contexte des clés JSON en cours de lecture. Il aide à savoir quelle clé est en train d'être construite et à transmettre cette information au système de contraintes.

#### `tokenizer.py`
Contient `Tokenizer`, l'implémentation du tokenizer ByteLevel BPE utilisé par le projet. Il charge le vocabulaire, la configuration et les règles de fusion (merges) depuis les fichiers du modèle. Il transforme le texte en identifiants de tokens et permet de retrouver le texte associé à un token. Les rangs des merges déterminent l'ordre d'application des fusions BPE.

#### `font_logo.py`
Contient `LogoGenerator`, un utilitaire d'affichage. Il produit un logo ASCII avec PyFiglet, centre le texte et permet un affichage monochrome ou bicolore. Ce module est décoratif : il ne participe pas à la sélection de fonction ni à la génération JSON.

### Fichiers de tests

Les fichiers de tests vérifient les composants isolément. Ils ne constituent pas des étapes de production du pipeline.

- `test_parsing.py` : options CLI, valeurs par défaut, alias historique et erreurs de chargement JSON (fichier absent, extension incorrecte, JSON invalide, encodage incorrect).
- `test_function_schema.py` : validation des paramètres, types, valeurs manquantes/inconnues, nombres non finis et arrondi des entiers.
- `test_json_decoder.py` : transitions du parseur JSON, espaces, chaînes échappées, séquences Unicode, nombres et tokens multi-caractères.
- `test_token_constraints.py` : vocabulaire, tokenizer, caches, tokens autorisés, contraintes de chaîne et de nombre, transitions JSON et cas limites.

Les tests peuvent utiliser des fixtures et des données temporaires afin de ne pas modifier les fichiers d'entrée réels.

## 3. Les fichiers de données

### Définitions des fonctions
`data/input/functions_definition.json` décrit les fonctions que le modèle peut choisir. Chaque entrée fournit au minimum un nom, une description, les paramètres (avec leur type et éventuellement leur description) et un type de retour.

Le programme lit ce fichier au démarrage. Les noms de fonctions et de paramètres ne doivent donc pas être codés en dur dans l'algorithme.

### Prompts d'entrée
`data/input/function_calling_tests.json` contient une liste d'objets comportant un champ `prompt`. Chaque prompt est validé par le modèle Pydantic `TestInput`.

### Résultats
Par défaut, les résultats sont enregistrés dans `data/output/function_calling_results.json`. Le fichier est un tableau JSON. Chaque élément contient :
- `prompt` : la demande originale ;
- `name` : la fonction sélectionnée ;
- `parameters` : les paramètres validés et normalisés.

Le résultat est sauvegardé après chaque prompt réussi. Une erreur sur un prompt ultérieur ne supprime donc pas les résultats précédemment enregistrés.

## 4. Fonctionnement complet : du prompt au JSON

Voici le cheminement d'une demande :

1. **Lancement** — `make run` lance la commande installée par le projet, via `uv run`.
2. **Arguments** — `parse_args()` détermine les chemins des fichiers et le modèle à utiliser.
3. **Chargement du schéma** — `FunctionSchema` lit et valide les fonctions disponibles.
4. **Chargement des prompts** — `load_prompts()` vérifie la structure du fichier d'entrée.
5. **Initialisation du modèle** — `Small_LLM_Model` charge le modèle local et expose les logits ainsi que les chemins des ressources tokenizer.
6. **Préparation des contraintes** — `TokenConstraints` construit les index de tokens et encode les noms de fonctions.
7. **Sélection de fonction** — `identify_function()` interroge le modèle token par token. Les contraintes ne laissent passer que les tokens qui correspondent à un nom de fonction défini.
8. **Lecture des paramètres** — le schéma fournit les noms et types des paramètres de la fonction choisie.
9. **Génération des valeurs** — `generate_parameters()` traite les paramètres dans l'ordre du schéma. Les générateurs de nombres et de chaînes utilisent le contexte de la demande et les contraintes JSON.
10. **Validation JSON progressive** — chaque token est vérifié par le décodeur et le système de contraintes.
11. **Normalisation** — `normalize_parameters()` contrôle les noms, types, valeurs finies et arrondis.
12. **Construction du résultat** — Pydantic valide l'objet `FunctionCallResult`.
13. **Sauvegarde et affichage** — `save_results()` écrit le résultat, puis le terminal affiche le JSON et les temps de traitement.

### Pourquoi utiliser le constrained decoding ?

Une consigne textuelle seule ne garantit pas qu'un petit modèle produise un JSON correct. Le *constrained decoding* agit directement sur les choix possibles du modèle : au lieu de lui demander simplement de respecter le format, le programme élimine les tokens qui ne respectent pas la grammaire JSON ou le schéma actif.

Les logits restent fournis par le modèle. Le programme filtre les choix autorisés, puis sélectionne parmi eux le token ayant le meilleur score. Il ne remplace donc pas la sélection sémantique de la fonction par une table de règles déterministes.

### Génération des nombres

Si le prompt contient un nombre explicite (en chiffres ou en lettres) et que le nombre de valeurs extraites correspond exactement au nombre de paramètres numériques de la fonction sélectionnée, ces valeurs peuvent être utilisées comme candidats contraints dans l'ordre de la demande. Dans les autres cas, le modèle génère les valeurs numériques. Les paramètres entiers sont ensuite arrondis avec la règle décimale *half up*.

### Génération des chaînes et regex

Les chaînes sont générées avec les informations de la fonction et du paramètre ainsi que le contexte des valeurs déjà produites. Les paramètres dont le nom indique un motif ou une regex passent ensuite par une normalisation dédiée. Celle-ci vise à produire une expression régulière JavaScript avec ses délimiteurs et ses flags, tout en tenant compte des instructions de la demande.

## 5. Installation, commandes et contrôles

Le sujet demande d'utiliser `uv`, d'installer les dépendances du projet et indique que le correcteur exécutera `uv sync`. La cible `install` du Makefile utilise donc cette même commande après l'affichage du header.

Commandes utiles :

```bash
# Installer/synchroniser les dépendances
uv sync
# ou
make install

# Exécuter l'application
make run

# Exécuter les tests
make test

# Vérifications standards
make lint

# Vérifications strictes (supplémentaires)
make lint-strict

# Afficher l'aide du Makefile
make help

# Supprimer les caches
make clean

# Supprimer également l'environnement virtuel
make fclean
```

### Différence entre les contrôles

- **Flake8** vérifie le style et certaines erreurs statiques Python.
- **Mypy** vérifie la cohérence des annotations de types.
- **Mypy --strict** active des contrôles supplémentaires ; c'est un contrôle plus exigeant que la cible standard.
- **Pytest** exécute les tests automatisés.

La cible `lint` suit les options Mypy demandées dans le sujet. La cible `lint-strict` est un contrôle complémentaire. Le succès du lint ne prouve pas à lui seul que toutes les générations du modèle sont correctes : les tests fonctionnels et une exécution réelle restent nécessaires.

## 6. Limites actuelles à connaître

- La sélection de fonction et la génération de valeurs sont dépendantes du modèle et de son vocabulaire. Les performances varient selon le matériel, le cache et le modèle téléchargé.
- La génération des paramètres implémentée dans `generate_parameters()` prend actuellement en charge les types `string`, `number`, `int` et `integer`.
- Les modèles et la couche de normalisation connaissent aussi les types `boolean`, `array` et `object`, mais la génération contrainte de ces valeurs n'est pas encore implémentée dans le pipeline. Il ne faut pas affirmer pendant l'évaluation que ces types sont déjà générés.
- La normalisation des regex couvre des cas utiles, mais elle ne constitue pas un moteur universel capable de déduire parfaitement toutes les intentions possibles en langage naturel.
- Le SDK `llm_sdk` est fourni avec le projet. Il faut utiliser son interface publique et ne pas dépendre de ses attributs ou méthodes privés.

## 7. Questions possibles d'évaluation — avec réponses

Les réponses ci-dessous sont des exemples de formulations. Il faut être capable de les expliquer avec ses propres mots et de montrer le code correspondant.

### A. Compréhension générale

**1. Quel est le but de Call Me Maybe ?**

Réponse : transformer une demande en langage naturel en appel de fonction structuré au format JSON. Le programme choisit une fonction parmi celles définies dans un fichier JSON, génère ses paramètres, les valide et enregistre le résultat.

**2. Qu'est-ce que le function calling ?**

Réponse : c'est une manière de faire produire à un modèle une intention d'appel structurée — un nom de fonction et des arguments — afin qu'un autre programme puisse ensuite interpréter ou exécuter cet appel.

**3. Pourquoi utiliser un petit modèle comme Qwen3-0.6B ?**

Réponse : c'est le modèle par défaut imposé/recommandé par le sujet. Le projet doit fonctionner avec lui. Comme un petit modèle peut avoir des difficultés à produire du JSON fiable, le décodage contraint renforce la validité de la sortie.

**4. Quelle est la différence entre un prompt et une définition de fonction ?**

Réponse : le prompt décrit ce que l'utilisateur veut faire. La définition décrit les fonctions disponibles, leur rôle et les paramètres qu'elles attendent. Le programme compare la demande aux descriptions pour sélectionner une fonction.

### B. Architecture et données

**5. Pourquoi les fonctions sont-elles décrites dans un fichier JSON externe ?**

Réponse : pour rendre le programme générique. On peut changer les fonctions et leurs paramètres sans modifier le code de génération, tant que le nouveau fichier respecte le modèle de données attendu.

**6. Quel est le rôle de Pydantic ?**

Réponse : valider la structure et les types des données à l'entrée et à la sortie. Par exemple, `FunctionDefinition` valide une définition de fonction et `TestInput` valide un prompt.

**7. À quoi sert `FunctionSchema` ?**

Réponse : charger les définitions, les indexer par nom, fournir les descriptions et paramètres d'une fonction, puis vérifier et normaliser les valeurs produites.

**8. Pourquoi séparer `parsing.py`, `models.py` et `function_schema.py` ?**

Réponse : chaque module a une responsabilité distincte. `parsing.py` gère les arguments et la lecture des fichiers, `models.py` définit les structures validées, et `function_schema.py` applique la logique métier liée aux fonctions et à leurs paramètres.

### C. Constrained decoding et JSON

**9. Explique le constrained decoding.**

Réponse : à chaque étape, le modèle propose des scores (logits) pour les tokens suivants. Le programme calcule les tokens autorisés selon le contexte JSON et le schéma. Les autres tokens sont écartés, puis le token ayant le meilleur score parmi ceux autorisés est choisi.

**10. Quelle est la différence entre les logits et les tokens autorisés ?**

Réponse : les logits sont les scores produits par le modèle pour son vocabulaire. Les tokens autorisés sont le sous-ensemble que les règles du programme permettent à cet instant. Le choix final combine les deux : meilleur score parmi les tokens autorisés.

**11. Quel est le rôle de `JSONDecoder` ?**

Réponse : suivre la syntaxe JSON caractère par caractère et maintenir un état. Il sait si le programme attend une clé, une valeur, une virgule, la fin d'une chaîne ou la suite d'un nombre. Il rejette une transition invalide.

**12. Pourquoi un token peut-il contenir plusieurs caractères ?**

Réponse : un tokenizer BPE découpe le texte en sous-mots, pas nécessairement en caractères individuels. Un token peut donc représenter plusieurs caractères. Le décodeur doit vérifier chaque caractère du token pour ne pas laisser passer une séquence invalide.

**13. À quoi sert `JSONState` ?**

Réponse : à représenter les différentes étapes du parsing JSON. Le décodeur modifie cet état après chaque caractère et `TokenConstraints` s'en sert pour décider quels tokens peuvent suivre.

**14. Pourquoi le programme utilise-t-il un tokenizer personnalisé ?**

Réponse : le système de contraintes doit connaître précisément la correspondance entre les tokens du modèle, leur texte, le vocabulaire et les fusions BPE. Le tokenizer permet de travailler avec les identifiants réellement utilisés par le modèle.

**15. Comment évite-t-on de générer un nom de fonction inconnu ?**

Réponse : les noms du schéma sont encodés en séquences de tokens. À chaque étape, seuls les tokens qui prolongent au moins un nom valide sont autorisés. La génération se termine lorsqu'une séquence complète correspond à un nom du schéma.

### D. Paramètres et validation

**16. Comment les paramètres sont-ils générés ?**

Réponse : après la sélection de la fonction, le programme récupère ses paramètres dans le schéma. Il les traite dans l'ordre, en utilisant le générateur de chaînes ou de nombres selon leur type. Les paramètres déjà générés sont transmis comme contexte.

**17. Comment sont traités les nombres écrits en lettres ?**

Réponse : les fonctions d'extraction identifient les mots numériques anglais et les convertissent en valeurs numériques. Par exemple, « ten and two » donne les valeurs 10 et 2. Ces valeurs ne sont utilisées comme candidats explicites que si leur nombre correspond exactement au nombre de paramètres numériques attendus.

**18. Pourquoi utiliser `Decimal` et `ROUND_HALF_UP` pour les entiers ?**

Réponse : pour appliquer une règle d'arrondi décimale explicite et éviter les surprises de l'arrondi binaire des flottants ou de la règle d'arrondi bancaire de certaines fonctions. Ainsi 26.5 devient 27 et -26.5 devient -27.

**19. Pourquoi vérifier les nombres finis ?**

Réponse : JSON ne représente pas correctement des valeurs telles que NaN ou l'infini comme nombres standards. Les rejeter évite d'écrire des résultats qui ne sont pas des nombres JSON valides.

**20. Comment les expressions régulières sont-elles traitées ?**

Réponse : les paramètres identifiés comme regex ou pattern passent par une fonction de normalisation qui vise la notation JavaScript `/pattern/flags`. Elle tient compte du texte de la demande pour certains flags et motifs. Ce traitement améliore les cas couverts, mais n'est pas une compréhension parfaite de toutes les expressions possibles.

**21. Tous les types déclarés dans `ParameterType` sont-ils générés ?**

Réponse : non. Le modèle de données et la normalisation connaissent string, number, int, integer, boolean, array et object. Mais le générateur actuel prend en charge string, number, int et integer. Boolean, array et object nécessitent encore une implémentation de génération contrainte.

### E. Robustesse, qualité et environnement

**22. Pourquoi sauvegarder les résultats après chaque prompt ?**

Réponse : pour préserver les appels déjà réussis si un prompt ultérieur échoue. La sauvegarde atomique écrit d'abord un fichier temporaire puis le remplace, ce qui réduit le risque de laisser un fichier incomplet.

**23. Pourquoi centraliser la lecture JSON dans `load_json_file()` ?**

Réponse : pour appliquer les mêmes contrôles à tous les fichiers : extension, existence, type de fichier, encodage UTF-8 et syntaxe JSON. Les erreurs sont transformées en messages explicites.

**24. À quoi sert `make install` ?**

Réponse : à afficher le header du projet puis lancer `uv sync`. Cette commande synchronise l'environnement à partir de `pyproject.toml` et du lockfile, conformément à la procédure demandée dans le sujet.

**25. Pourquoi le correcteur lance-t-il `uv sync` ?**

Réponse : parce que le sujet indique que le reviewer et la moulinette utiliseront cette commande. Les dépendances nécessaires doivent donc être déclarées dans le projet et le dépôt doit contenir les fichiers de configuration uv attendus.

**26. Quelle est la différence entre `make lint` et `make lint-strict` ?**

Réponse : `make lint` exécute Flake8 et Mypy avec les options prescrites. `make lint-strict` exécute Flake8 et Mypy avec `--strict`, ce qui active davantage de vérifications de typage.

**27. Pourquoi ne pas modifier `llm_sdk` ?**

Réponse : c'est un SDK fourni pour interagir avec le modèle. Le projet doit l'utiliser via son interface publique. Modifier le SDK ou appeler ses attributs privés rendrait la solution fragile et contraire aux consignes du sujet.

**28. Comment vérifier le projet avant de le présenter ?**

Réponse : synchroniser l'environnement avec `uv sync`, lancer `make lint`, `make lint-strict` et `make test`, puis effectuer une exécution réelle avec `make run`. Il faut examiner le JSON produit et tester des cas normaux et des cas limites.

### F. Questions pratiques que l'évaluateur peut poser

**29. Si on ajoute une nouvelle fonction au fichier de définitions, faut-il modifier le code Python ?**

Réponse : normalement non. Le schéma est chargé à l'exécution et les noms et paramètres sont construits dynamiquement. Il faut toutefois que la fonction utilise des types de paramètres que le pipeline sait actuellement générer.

**30. Que se passe-t-il si le fichier JSON d'entrée est invalide ?**

Réponse : le chargement détecte l'erreur de syntaxe ou de lecture et renvoie un message explicite. Le programme arrête le démarrage proprement au lieu de poursuivre avec des données incohérentes.

**31. Que se passe-t-il si le modèle propose un token incompatible avec la syntaxe JSON ?**

Réponse : ce token ne fait pas partie de l'ensemble autorisé et ne peut donc pas être choisi à cette étape.

**32. Que se passe-t-il si un paramètre obligatoire manque ?**

Réponse : la validation de `FunctionSchema.normalize_parameters()` compare les paramètres reçus à ceux attendus et signale le paramètre manquant.

**33. Est-ce que le programme exécute réellement la fonction sélectionnée ?**

Réponse : le projet génère et enregistre un appel structuré. Il prépare la représentation JSON de la fonction et de ses arguments ; il ne s'agit pas d'un moteur qui exécute automatiquement le code métier de toutes les fonctions décrites.

**34. Quelle est la principale limite actuelle du projet ?**

Réponse : la génération contrainte des paramètres ne prend pas encore en charge tous les types du schéma. Elle prend en charge les chaînes et les nombres, y compris les entiers. Les types booléen, tableau et objet doivent encore être ajoutés au générateur.

## 8. Conseils pour réussir l'évaluation

- Savoir expliquer le pipeline sans lire le document : prompt → choix de fonction → paramètres → validation → sauvegarde.
- Savoir montrer où les définitions de fonctions sont chargées et prouver qu'elles ne sont pas codées en dur.
- Être capable d'expliquer la différence entre logits, tokens, tokenizer, décodeur JSON et contraintes.
- Expliquer les limites actuelles honnêtement, en particulier les types non pris en charge par la génération.
- Lancer les commandes de contrôle soi-même et conserver les résultats réels. Ne pas annoncer qu'un test passe sans l'avoir exécuté.
- Être capable de justifier chaque choix de conception et de naviguer directement vers le fichier concerné pendant la soutenance.
