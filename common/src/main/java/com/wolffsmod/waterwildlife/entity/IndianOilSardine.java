package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Indian oil sardine, Indische Ölsardine, sardinelle indienne. Millions of tons of it have fed southern India. */
public class IndianOilSardine extends WildFish
{
    public IndianOilSardine(EntityType<? extends IndianOilSardine> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.INDIAN_OIL_SARDINE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.indian_oil_sardine.";
    }
}
