package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Long-spined sea urchin, Diademseeigel, oursin diadème. Turns its needles towards any shadow. */
public class LongSpinedSeaUrchin extends WildWalker
{
    public LongSpinedSeaUrchin(EntityType<? extends LongSpinedSeaUrchin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LONG_SPINED_SEA_URCHIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.long_spined_sea_urchin.";
    }
}
