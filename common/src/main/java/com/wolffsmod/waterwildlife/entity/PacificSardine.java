package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pacific sardine, Pazifische Sardine, sardine du Pacifique. Shoals of it feed the seas off California, Chile and Australia. */
public class PacificSardine extends WildFish
{
    public PacificSardine(EntityType<? extends PacificSardine> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PACIFIC_SARDINE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pacific_sardine.";
    }
}
