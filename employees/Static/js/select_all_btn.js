document.addEventListener("DOMContentLoaded", function() {
    // Find the action container
    const actionContainer = document.querySelector('.actions');
    if (!actionContainer) return;
    
    // Check if the total count is greater than the current page count
    const actionCounter = document.querySelector('.action-counter');
    if (!actionCounter) return;

    // Create a new "Select All (Entire Database)" button
    const selectAllBtn = document.createElement('button');
    selectAllBtn.type = 'button';
    selectAllBtn.className = 'button btn btn-info'; // Jazzmin styles
    selectAllBtn.style.marginLeft = '10px';
    selectAllBtn.style.fontWeight = 'bold';
    
    // Try to get total count from the span if it exists
    let totalCountText = "";
    const allSpan = document.querySelector('.all');
    if (allSpan) {
        totalCountText = allSpan.innerText.replace('Select all ', '').trim();
    } else {
        totalCountText = "All";
    }
    
    selectAllBtn.innerText = "Select " + totalCountText;
    
    let isSelectAllActive = false;

    // Add click event
    selectAllBtn.addEventListener('click', function(e) {
        e.preventDefault();
        isSelectAllActive = true;
        
        // 1. Check the master action toggle
        const actionToggle = document.querySelector('#action-toggle');
        if (actionToggle && !actionToggle.checked) {
            actionToggle.click();
        }
        
        // 2. Click the hidden "Select all X employees" link that Django provides
        setTimeout(function() {
            const questionLink = document.querySelector('.question');
            if (questionLink) {
                questionLink.click();
            }
            
            // Highlight button to show it worked
            selectAllBtn.innerText = "✓ Selected " + totalCountText;
            selectAllBtn.className = 'button btn btn-success';
        }, 50);
    });

    // 3. Intercept form submission to guarantee select_across is passed
    const form = document.querySelector('#changelist-form') || document.querySelector('form');
    if (form) {
        form.addEventListener('submit', function() {
            if (isSelectAllActive) {
                let hiddenInput = document.querySelector('input[name="select_across"]');
                if (!hiddenInput) {
                    hiddenInput = document.createElement('input');
                    hiddenInput.type = 'hidden';
                    hiddenInput.name = 'select_across';
                    form.appendChild(hiddenInput);
                }
                hiddenInput.value = '1';
            }
        });
    }
    
    // Append to actions container next to 'Go'
    actionContainer.appendChild(selectAllBtn);
    
    // Hide the ugly text that Jazzmin misaligns
    if (actionCounter) {
        actionCounter.style.display = 'none';
    }
});
