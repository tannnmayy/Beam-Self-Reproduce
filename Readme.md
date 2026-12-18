work in progress towards gsoc apache beam 2027 


## What the project is
So essentially Wikipedia publishes every edit as a live stream, some edits are vandalism and get undone (reverted) later, WIKIMEDIA now runs a ML model that scores each edit revert risk and publishes these scores live and those reverts show up later as tags on other streams. Now this project aims on creating a pipeline that reads both streams with *beam*, then wait to learn each edits real outcome and then measure how good Wikimedia's model is on each individual wiki. 

What my goal from this project is to essentially get to know BEAM as a user and then help grow and improve APACHE BEAM.

## Status
- [✓] Step 1: record and explore the two Wikimedia streams
- [ ] Step 2: a Beam source for the stream
- [ ] Step 3: label each edit as reverted or not
- [ ] Step 4: first results
