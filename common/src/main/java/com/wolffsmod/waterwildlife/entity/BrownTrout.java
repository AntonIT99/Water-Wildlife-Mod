package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Brown trout, Bachforelle, truite fario. Holds a place of its own in the current. */
public class BrownTrout extends WildFish
{
    public BrownTrout(EntityType<? extends BrownTrout> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BROWN_TROUT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.brown_trout.";
    }
}
