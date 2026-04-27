"""
Simple DITA Demo Content Downloader
Creates sample DITA files for testing when direct download fails
"""

import os
from pathlib import Path

def create_sample_dita_content():
    """Create sample DITA content for testing"""
    
    # Target directory
    examples_dir = Path(__file__).parent / "examples" / "dita_demo_content"
    examples_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample DITA topics based on Thunderbird documentation
    sample_files = {
        "c_FAQ.dita": """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE concept PUBLIC "-//OASIS//DTD DITA Concept//EN" "concept.dtd">
<concept id="c_FAQ">
  <title>Frequently Asked Questions</title>
  <shortdesc>Common questions and answers about Thunderbird email client.</shortdesc>
  <conbody>
    <section>
      <title>General Questions</title>
      <p>Thunderbird is a free, open-source email client developed by Mozilla.</p>
    </section>
    <section>
      <title>Installation</title>
      <p>Thunderbird can be installed on Windows, macOS, and Linux operating systems.</p>
    </section>
  </conbody>
</concept>""",
        
        "c_architecture_overview.dita": """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE concept PUBLIC "-//OASIS//DTD DITA Concept//EN" "concept.dtd">
<concept id="c_architecture_overview">
  <title>Architecture Overview</title>
  <shortdesc>Overview of Thunderbird's software architecture and components.</shortdesc>
  <conbody>
    <section>
      <title>Core Components</title>
      <p>Thunderbird consists of several core components including the mail client, address book, and calendar integration.</p>
    </section>
    <section>
      <title>Extension System</title>
      <p>The extension system allows third-party developers to add functionality to Thunderbird.</p>
    </section>
  </conbody>
</concept>""",
        
        "t_setting_up_email.dita": """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE task PUBLIC "-//OASIS//DTD DITA Task//EN" "task.dtd">
<task id="t_setting_up_email">
  <title>Setting Up Email Account</title>
  <shortdesc>Instructions for configuring an email account in Thunderbird.</shortdesc>
  <taskbody>
    <steps>
      <step>
        <cmd>Open Thunderbird</cmd>
        <info>Launch the Thunderbird application from your desktop or applications folder.</info>
      </step>
      <step>
        <cmd>Click on Account Settings</cmd>
        <info>Navigate to the Tools menu and select Account Settings.</info>
      </step>
      <step>
        <cmd>Add New Account</cmd>
        <info>Click the "Add Mail Account" button to begin the setup process.</info>
      </step>
      <step>
        <cmd>Enter Email Information</cmd>
        <info>Type your name, email address, and password when prompted.</info>
      </step>
      <step>
        <cmd>Complete Setup</cmd>
        <info>Follow the automatic configuration wizard to complete the account setup.</info>
      </step>
    </steps>
  </taskbody>
</task>""",
        
        "r_keyboard_shortcuts.dita": """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE reference PUBLIC "-//OASIS//DTD DITA Reference//EN" "reference.dtd">
<reference id="r_keyboard_shortcuts">
  <title>Keyboard Shortcuts Reference</title>
  <shortdesc>Comprehensive list of keyboard shortcuts available in Thunderbird.</shortdesc>
  <refbody>
    <section>
      <title>Mail Navigation</title>
      <dl>
        <dlentry>
          <dt>Ctrl+N</dt>
          <dd>Create new message</dd>
        </dlentry>
        <dlentry>
          <dt>Ctrl+R</dt>
          <dd>Reply to message</dd>
        </dlentry>
        <dlentry>
          <dt>Ctrl+Enter</dt>
          <dd>Send message</dd>
        </dlentry>
      </dl>
    </section>
    <section>
      <title>Folder Operations</title>
      <dl>
        <dlentry>
          <dt>Ctrl+Shift+F</dt>
          <dd>Search messages</dd>
        </dlentry>
        <dlentry>
          <dt>Delete</dt>
          <dd>Delete selected message</dd>
        </dlentry>
      </dl>
    </section>
  </refbody>
</reference>""",
        
        "c_email_security.dita": """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE concept PUBLIC "-//OASIS//DTD DITA Concept//EN" "concept.dtd">
<concept id="c_email_security">
  <title>Email Security Features</title>
  <shortdesc>Overview of security features available in Thunderbird.</shortdesc>
  <conbody>
    <section>
      <title>Encryption Support</title>
      <p>Thunderbird supports PGP and S/MIME encryption for secure email communication.</p>
    </section>
    <section>
      <title>Phishing Protection</title>
      <p>Built-in phishing detection helps protect against malicious emails.</p>
    </section>
    <section>
      <title>Junk Mail Filtering</title>
      <p>Adaptive junk mail filters automatically detect and filter spam messages.</p>
    </section>
  </conbody>
</concept>""",
        
        "t_importing_messages.dita": """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE task PUBLIC "-//OASIS//DTD DITA Task//EN" "task.dtd">
<task id="t_importing_messages">
  <title>Importing Messages from Other Clients</title>
  <shortdesc>How to import email messages from other email clients into Thunderbird.</shortdesc>
  <taskbody>
    <prereq>
      <p>Before importing, ensure you have access to your previous email client's data files.</p>
    </prereq>
    <steps>
      <step>
        <cmd>Open Import Wizard</cmd>
        <info>Go to Tools > Import to open the import wizard.</info>
      </step>
      <step>
        <cmd>Select Import Type</cmd>
        <info>Choose the type of data you want to import (mail, address books, settings).</info>
      </step>
      <step>
        <cmd>Choose Source Application</cmd>
        <info>Select the email client you want to import from.</info>
      </step>
      <step>
        <cmd>Complete Import</cmd>
        <info>Follow the wizard prompts to complete the import process.</info>
      </step>
    </steps>
    <result>
      <p>Your messages and settings will be imported into Thunderbird.</p>
    </result>
  </taskbody>
</task>""",
        
        "c_addons_extensions.dita": """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE concept PUBLIC "-//OASIS//DTD DITA Concept//EN" "concept.dtd">
<concept id="c_addons_extensions">
  <title>Add-ons and Extensions</title>
  <shortdesc>Information about Thunderbird's extension system and available add-ons.</shortdesc>
  <conbody>
    <section>
      <title>Extension Types</title>
      <p>Thunderbird supports various types of extensions including themes, language packs, and functional extensions.</p>
    </section>
    <section>
      <title>Popular Extensions</title>
      <p>Popular extensions include calendar integration, advanced filtering, and enhanced compose features.</p>
    </section>
    <section>
      <title>Installing Extensions</title>
      <p>Extensions can be installed from the Thunderbird Add-ons Manager or external sources.</p>
    </section>
  </conbody>
</concept>""",
        
        "User_Guide-resonly-all-topics.ditamap": """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE map PUBLIC "-//OASIS//DTD DITA Map//EN" "map.dtd">
<map id="User_Guide_resonly_all_topics">
  <title>Thunderbird User Guide</title>
  
  <topicref href="c_FAQ.dita" navtitle="FAQ" type="concept"/>
  <topicref href="c_architecture_overview.dita" navtitle="Architecture Overview" type="concept"/>
  <topicref href="t_setting_up_email.dita" navtitle="Setting Up Email" type="task"/>
  <topicref href="r_keyboard_shortcuts.dita" navtitle="Keyboard Shortcuts" type="reference"/>
  <topicref href="c_email_security.dita" navtitle="Email Security" type="concept"/>
  <topicref href="t_importing_messages.dita" navtitle="Importing Messages" type="task"/>
  <topicref href="c_addons_extensions.dita" navtitle="Add-ons and Extensions" type="concept"/>
  
  <reltable>
    <title>Related Topics</title>
    <relrow>
      <relcell>
        <topicref href="c_FAQ.dita" navtitle="FAQ"/>
      </relcell>
      <relcell>
        <topicref href="t_setting_up_email.dita" navtitle="Setting Up Email"/>
      </relcell>
    </relrow>
    <relrow>
      <relcell>
        <topicref href="c_architecture_overview.dita" navtitle="Architecture"/>
      </relcell>
      <relcell>
        <topicref href="c_addons_extensions.dita" navtitle="Extensions"/>
      </relcell>
    </relrow>
  </reltable>
</map>""",
        
        "master_control.ditamap": """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE map PUBLIC "-//OASIS//DTD DITA Map//EN" "map.dtd">
<map id="master_control">
  <title>Thunderbird Documentation Master Map</title>
  
  <mapref href="User_Guide-resonly-all-topics.ditamap"/>
  
  <topicref collection-type="family">
    <topicref href="topics/c_FAQ.dita" navtitle="FAQ"/>
    <topicref href="topics/c_architecture_overview.dita" navtitle="Architecture"/>
    <topicref href="topics/t_setting_up_email.dita" navtitle="Email Setup"/>
  </topicref>
</map>"""
    }
    
    # Create topics directory
    topics_dir = examples_dir / "topics"
    topics_dir.mkdir(exist_ok=True)
    
    # Write files
    for filename, content in sample_files.items():
        if filename.startswith(('c_', 't_', 'r_')):
            # Topic files go in topics directory
            filepath = topics_dir / filename
        else:
            # Map files go in root
            filepath = examples_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Created: {filepath}")
    
    # Create a smaller sample directory for quick testing
    sample_dir = Path(__file__).parent / "examples" / "dita_sample"
    sample_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy a few key files to sample directory
    key_files = [
        "c_FAQ.dita",
        "t_setting_up_email.dita", 
        "c_email_security.dita",
        "User_Guide-resonly-all-topics.ditamap"
    ]
    
    for filename in key_files:
        if filename in sample_files:
            sample_filepath = sample_dir / filename
            with open(sample_filepath, 'w', encoding='utf-8') as f:
                f.write(sample_files[filename])
            print(f"Created sample: {sample_filepath}")
    
    print(f"\n✅ Sample DITA content created successfully!")
    print(f"Full demo: {examples_dir}")
    print(f"Quick sample: {sample_dir}")
    
    # Count files
    demo_topics = list(examples_dir.rglob("*.dita"))
    demo_maps = list(examples_dir.rglob("*.ditamap"))
    print(f"Demo files: {len(demo_topics)} topics, {len(demo_maps)} maps")
    
    sample_topics = list(sample_dir.rglob("*.dita"))
    sample_maps = list(sample_dir.rglob("*.ditamap"))
    print(f"Sample files: {len(sample_topics)} topics, {len(sample_maps)} maps")

if __name__ == "__main__":
    create_sample_dita_content()
