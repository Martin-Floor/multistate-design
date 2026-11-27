import xml.etree.ElementTree as ElementTree

class features:

    class residueFeatures:

        def __init__(self):
            self.type = 'feature'

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('ResidueFeatures')

    class hBondFeatures:

        def __init__(self, scorefxn=None):
            self.type = 'feature'
            self.scorefxn = scorefxn

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('HBondFeatures')
            if self.scorefxn:
                if isinstance(self.scorefxn, str):
                    self.root.set('scorefxn', self.scorefxn)
                else:
                    self.root.set('scorefxn', self.scorefxn.name)

    class saltBridgeFeatures:

        def __init__(self):
            self.type = 'feature'

        def generateXml(self):
            self.xml = ElementTree
            self.root = self.xml.Element('SaltBridgeFeatures')
