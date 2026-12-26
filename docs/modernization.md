# Repository modernization

The public tree separates application code and benchmarks from the restricted research archive. The existing backend, frontend, firmware and benchmark entry points retain their paths. The new `research/` directory contains the verified BME11 aggregate release, exact reference methods and the artifact catalog. `scripts/` contains the offline audit and restoration commands.

One hundred tracked dataset and historical result files were removed from the release tree after verifying private copies. The original working tree and Git history retain their versions. Generated stores, caches, dependencies, paid run outputs and credentials are excluded from the public tree. The original lockfile and older prompt and evaluator implementations remain in the private snapshot.

The application lock now uses FastAPI 0.168.5, Starlette 1.11.2, Uvicorn 0.58.0 and python-dotenv 1.2.5. The frontend uses Next.js 16.5.3, React 19.3.1 and TypeScript 6.0.3. ESLint stays on 9.39.5 because several plugins selected by eslint-config-next 16.5.3 declare peer support only through ESLint 9. The production API origin is now configurable for both HTTP and WebSocket clients.

Validation covered the 86 runtime and 24 evaluator tests with the restricted fixtures restored, local runtime boot and shutdown, account and WebSocket smoke checks, the frontend production build and root page, and all 15 BME11 means on 4,850 matched score rows. Research assets removed from the public tree were restored into a test directory and verified by byte count and SHA-256. The project's Git history was reviewed without changing existing commits.

Live provider calls, live Neo4j with user data, and physical ESP32 audio were outside the offline validation. Public access to the private research snapshot requires maintainer authorization. A source-code license and redistribution permissions for restricted assets have not been established in the repository.
