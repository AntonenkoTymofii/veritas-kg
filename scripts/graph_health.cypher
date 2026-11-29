// Кількість вузлів кожного типу
MATCH (n) RETURN labels(n)[0] AS label, count(*) AS count ORDER BY count DESC;

// Кількість зв'язків кожного типу
MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY count DESC;

// Сутності без MENTIONED_IN (має бути 0; курси з corpus.yaml не рахуються)
MATCH (n) WHERE NOT n:Chunk AND n.source IS NULL AND NOT (n)-[:MENTIONED_IN]->()
RETURN labels(n)[0] AS label, n.name AS name LIMIT 50;

// Поняття без жодного змістовного зв'язку (лише MENTIONED_IN)
MATCH (c:Concept) WHERE NOT (c)-[:INTRODUCES|IS_A|DEPENDS_ON|RELATED_TO|PRACTICES|USES]-()
RETURN count(c) AS isolated_concepts, collect(c.name)[0..15] AS examples;

// Зв'язки без джерела (має бути 0)
MATCH ()-[r]->() WHERE type(r) <> 'MENTIONED_IN' AND size(coalesce(r.chunk_ids, [])) = 0
RETURN type(r) AS type, count(*) AS count;

// Фрагменти, з яких ще нічого не витягнуто
MATCH (c:Chunk) WHERE NOT (c)<-[:MENTIONED_IN]-()
RETURN count(c) AS chunks_without_entities;

// Найзв'язніші поняття (для візуального огляду в Neo4j Browser)
MATCH (c:Concept)-[r]-(other) WHERE NOT other:Chunk
RETURN c.name AS concept, count(r) AS degree ORDER BY degree DESC LIMIT 10;
