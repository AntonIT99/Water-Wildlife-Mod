package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Longfin batfish, Langflossen-Fledermausfisch, platax à longues nageoires. A tall silver disc. */
public class LongfinBatfish extends WildFish
{
    public LongfinBatfish(EntityType<? extends LongfinBatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LONGFIN_BATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.longfin_batfish.";
    }
}
