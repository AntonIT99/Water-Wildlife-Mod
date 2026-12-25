package com.wolffsmod.waterwildlife.guide;

import org.junit.jupiter.api.Test;

import net.minecraft.nbt.CompoundTag;

import static org.junit.jupiter.api.Assertions.assertEquals;

class RevealTest
{
    @Test
    void withoutAChoiceTheConfigDecides()
    {
        assertEquals(false, FieldGuide.isRevealed(new CompoundTag(), false));
        assertEquals(true, FieldGuide.isRevealed(new CompoundTag(), true));
    }

    @Test
    void theCommandOverridesTheConfigBothWays()
    {
        for (boolean byDefault : new boolean[]{false, true})
        {
            CompoundTag kept = new CompoundTag();
            FieldGuide.choose(kept, !byDefault, byDefault);
            assertEquals(!byDefault, FieldGuide.isRevealed(kept, byDefault));
            FieldGuide.choose(kept, byDefault, byDefault);
            assertEquals(byDefault, FieldGuide.isRevealed(kept, byDefault));
            assertEquals(!byDefault, FieldGuide.isRevealed(kept, !byDefault), "A choice equal to the config was kept");
        }
    }
}
