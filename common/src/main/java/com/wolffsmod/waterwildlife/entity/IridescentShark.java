package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Iridescent shark, Haiwels, panga. A catfish that travels the Mekong in shoals. */
public class IridescentShark extends WildFish
{
    public IridescentShark(EntityType<? extends IridescentShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.IRIDESCENT_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.iridescent_shark.";
    }
}
