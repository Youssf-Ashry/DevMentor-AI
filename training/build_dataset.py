import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.prompts import STRUCTURED_SYSTEM, STRUCTURED_USER
from backend.core import REFUSAL, Chunk, format_context




ROWS = [
    (0,"Lifecycle","Which activities occur during a software lifecycle?","List the common phases of developing software.","Typical activities are planning, requirements analysis, design, implementation, testing, deployment and maintenance. They may repeat rather than occur only once."),
    (0,"Requirements","What happens during planning?","What does the planning activity establish?","Planning establishes objectives, scope, risks and resources."),
    (0,"Deployment","What does deployment achieve?","Explain the deployment phase in one sentence.","Deployment makes the software available to users."),
    (1,"Waterfall","When can Waterfall be useful?","Which project conditions favor a sequential lifecycle?","Waterfall may be useful when requirements are stable and formal approvals are important. Late changes can be costly."),
    (1,"Agile","Does being Agile mean having no documentation?","Can Agile teams still plan and document their work?","Yes. Agile emphasizes iterative and incremental delivery, feedback and responding to change; it does not mean having no plan or documentation."),
    (1,"Agile","How do Agile teams manage change?","Describe feedback during Agile development.","Agile teams deliver small increments, evaluate the outcomes and adjust subsequent work based on feedback."),
    (2,"Scrum","What is the purpose of the product backlog?","Explain the product backlog in Scrum.","The product backlog is an ordered list of work."),
    (2,"Scrum","Who is accountable for maximizing product value?","Which Scrum accountability manages the product backlog?","The Product Owner is accountable for maximizing product value and managing the backlog."),
    (2,"Scrum","What does the Definition of Done describe?","When is an increment considered done?","The Definition of Done describes the quality conditions an increment must satisfy."),
    (3,"Maintenance","What does corrective maintenance do?","Which maintenance type fixes defects?","Corrective maintenance fixes defects."),
    (3,"Technical debt","Why is technical debt a concern?","Explain technical debt to a beginner.","Technical debt is additional future effort caused by choosing a short-term solution. Teams can track it and address it through refactoring, tests and deliberate improvements."),
    (3,"Refactoring","Does refactoring intentionally change external behavior?","What is the goal of refactoring code?","Refactoring changes internal code structure without intentionally changing externally observable behavior."),
    (4,"Requirements","Is a response-time limit a functional requirement?","Classify response time as a requirement.","A response-time limit is a non-functional requirement because it describes a performance constraint or quality attribute."),
    (4,"Acceptance criteria","Why are acceptance criteria useful?","What do acceptance criteria specify?","Acceptance criteria explain the conditions under which a story or feature is considered acceptable."),
    (4,"Requirements","Give a measurable performance requirement from the notes.","What is a testable search performance constraint?","An example is that 95 percent of search requests complete within 300 milliseconds under the agreed load."),
    (5,"Architecture","What are the responsibilities of a layered web application?","Explain the presentation, logic and data layers.","The presentation layer handles user interaction, business logic implements rules, and the data-access layer handles storage."),
    (5,"Cohesion","What does high cohesion mean?","Explain cohesion between related responsibilities.","High cohesion means that related responsibilities belong together."),
    (5,"Separation of concerns","Why divide a system into distinct parts?","Explain separation of concerns.","Separation of concerns divides a system into parts with distinct responsibilities. Clear interfaces and dependency boundaries make modifications and tests easier."),
    (6,"HTTP","Which HTTP method retrieves a representation?","What is GET normally used for?","GET retrieves a representation of a resource."),
    (6,"HTTP","What does a 404 response signify?","Explain the HTTP status code 404.","HTTP 404 means that the requested resource was not found."),
    (6,"API design","What practices help make an API reliable to use?","How should an API handle its contract?","APIs should validate inputs, handle errors and document their contracts."),
    (7,"Monolith","Why might a small team choose a monolith?","When is a modular monolith a sensible starting point?","A monolith can be simpler for a small team to develop, test and operate. A modular monolith can be a sensible starting point when the system is small or its boundaries are evolving."),
    (7,"Microservices","What are the operational costs of distributed services?","Name challenges introduced by microservices.","Microservices introduce network failures, distributed data, observability and coordination complexity, even though they may allow independent scaling and deployment."),
    (7,"Microservices","Are microservices always a better architecture?","Should every system use microservices?","No. Microservices are not automatically better and add distributed-system complexity."),
    (8,"Testing","What does system testing check?","Describe the scope of a system test.","A system test checks the integrated application against its requirements."),
    (8,"Testing","Why are end-to-end tests expensive?","Explain the scope and cost of end-to-end testing.","End-to-end tests simulate a complete user workflow and are often more costly to run and maintain."),
    (8,"Acceptance testing","What does acceptance testing evaluate?","How do acceptance tests relate to user needs?","Acceptance testing checks whether the delivered product satisfies agreed user or business needs."),
    (9,"Validation","What does building the right product mean?","Which quality activity checks actual user needs?","Validation checks whether the resulting product meets actual user needs; it is summarized as building the right product."),
    (9,"Testing limitations","Can testing prove a complex program has no defects?","Does passing tests establish that software is bug-free?","No. Testing cannot prove a nontrivial program contains no defects. It supplies evidence about behavior under the conditions tested."),
    (9,"Validation","What activities contribute to validation?","Name ways to validate a product.","Feedback and acceptance testing can contribute to validation."),
    (10,"Boundary testing","What values should boundary value analysis cover?","How would you test an input at its limit?","Boundary value analysis tests edge values, such as just below, at and just above an input limit."),
    (10,"Bug reporting","What belongs in a useful bug report?","List key information for reporting a defect.","A good bug report includes reproduction steps, expected and actual behavior, and relevant environment details."),
    (10,"Test cases","What does a test case specify?","Describe the contents of a test case.","A test case specifies inputs, conditions, expected results and sometimes setup or cleanup."),
    (11,"Code quality","Does static analysis run the program?","How is static analysis performed?","Static analysis examines code without running it."),
    (11,"Test coverage","Does high test coverage prove the tests are good?","What are the limitations of code coverage?","Coverage reports which parts of code were exercised. High coverage alone does not prove tests are meaningful or requirements are satisfied."),
    (11,"Quality attributes","Name examples of software quality attributes.","Which qualities matter beyond features?","Quality attributes include maintainability, reliability, security, usability and performance."),
    (12,"Git","What is the Git staging area for?","Explain what staging changes does.","The staging area selects changes for the next commit."),
    (12,"Git","What does a commit record?","Describe a Git commit simply.","A commit records a snapshot with metadata and a message."),
    (12,"Git","Are Git and GitHub the same thing?","Distinguish Git from GitHub.","Git is a distributed version control system. GitHub hosts Git repositories and adds collaboration tools."),
    (13,"Git collaboration","What is a pull request?","Why do developers open pull requests?","A pull request proposes changes for review before merging them into a target branch."),
    (13,"Git commands","Does git fetch integrate remote changes into the current branch?","Explain what git fetch does.","No. Git fetch downloads remote updates without merging them into the current branch."),
    (13,"Git commands","What does git push send?","Explain the purpose of pushing in Git.","Git push sends local references and objects to a remote repository."),
    (14,"Continuous integration","What is the purpose of CI?","Describe continuous integration in a project.","Continuous integration means integrating changes frequently and automatically checking them with builds and tests."),
    (14,"CI pipeline","What stages might a CI pipeline include?","List common automation steps in a delivery pipeline.","A pipeline can install dependencies, lint source code, run tests, create artifacts and deploy."),
    (14,"Configuration","Why separate configuration from source code?","How can build reliability be improved?","Repeatable build steps and separating configuration from source code improve reliability."),
    (15,"Security","Should an API key be committed to Git?","How should secrets be treated in source control?","Secrets such as API keys should not be committed to Git."),
    (15,"Deployment","What is the purpose of a rollback?","What happens when a deployment needs to be rolled back?","A rollback restores a previous known-good release when a deployment causes issues."),
    (15,"Observability","How do logs and metrics differ?","What are useful forms of observing a running system?","Monitoring observes system health, logs describe events, and metrics measure behavior."),
]


VALIDATION_GROUPS = {2, 8, 14, 20, 26, 32, 38, 44}
NEGATIVE_TRAIN = ["How do I bake sourdough bread?", "Which planet is closest to the Sun?", "Explain photosynthesis.", "How do I repair a bicycle tire?", "What is the chemical formula for table salt?", "Name the largest ocean.", "Who wrote Hamlet?", "What are the symptoms of influenza?", "Tell me tomorrow's weather.", "What is the tallest mountain?", "What is the price of gold today?", "How can I grow tomatoes?", "Explain a chess opening.", "How do I cook rice?", "Name a famous painter.", "What is the speed of sound in water?"]
NEGATIVE_VAL = ["Who painted the Mona Lisa?", "What is the boiling point of water?", "Which animal is the fastest?", "What is the exchange rate today?"]

def build():
    raw = json.loads((ROOT / 'vector_db/chunks.json').read_text(encoding='utf-8'))
    if len(raw) != 16:
        raise RuntimeError('The curated dataset expects the original 16 source chunks. Review mappings before rebuilding.')
    chunks = [Chunk(**item) for item in raw]
    rng = random.Random(3407)
    train, val = [], []
    def example(q, topic, answer, relevant, group):
        choices = [i for i in range(len(chunks)) if i != relevant and (relevant is None or chunks[i].source != chunks[relevant].source)]
        ids = rng.sample(choices, rng.choice([1,2,3]))
        if relevant is not None: ids.append(relevant)
        rng.shuffle(ids)
        source_ids = [ids.index(relevant)+1] if relevant is not None else []
        context = format_context([chunks[i] for i in ids])
        target = {'topic':topic,'answer':answer,'source_ids':source_ids}
        return {'group':group,'question':q,'target':target,'messages':[{'role':'system','content':STRUCTURED_SYSTEM},{'role':'user','content':STRUCTURED_USER.format(context=context,question=q)},{'role':'assistant','content':json.dumps(target,ensure_ascii=False,separators=(',',':'))}]}
    for i,(source,topic,q1,q2,answer) in enumerate(ROWS):
        split = val if i in VALIDATION_GROUPS else train
        for q in (q1,q2): split.append(example(q,topic,answer,source,f'concept-{i:02d}'))
    for split, questions, label in ((train,NEGATIVE_TRAIN,'train'),(val,NEGATIVE_VAL,'validation')):
        for i,q in enumerate(questions): split.append(example(q,'Out of scope',REFUSAL,None,f'negative-{label}-{i}'))
    rng.shuffle(train); rng.shuffle(val)
    assert not ({x['group'] for x in train} & {x['group'] for x in val})
    assert not ({x['question'].casefold() for x in train} & {x['question'].casefold() for x in val})
    out = ROOT / 'training'; out.mkdir(exist_ok=True)
    for name, rows in [('train',train),('validation',val)]:
        (out / f'{name}.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
    metadata = {'training_examples':len(train),'validation_examples':len(val),'training_concept_groups':len(ROWS)-len(VALIDATION_GROUPS),'validation_concept_groups':len(VALIDATION_GROUPS),'seed':3407,'source_chunks_sha256':hashlib.sha256((ROOT/'vector_db/chunks.json').read_bytes()).hexdigest(),'notes':'Original DevMentor educational source passages, authored Q&A and shuffled distractor references. Validation groups held out, same knowledge corpus.'}
    (out / 'dataset_manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(metadata)
    return train,val,metadata

if __name__ == '__main__': build()
