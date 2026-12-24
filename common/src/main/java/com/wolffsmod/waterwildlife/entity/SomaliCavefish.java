package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Somali cavefish, Somalischer Höhlenfisch, poisson cavernicole de Somalie. Without eyes, scales or a day of 24 hours. */
public class SomaliCavefish extends WildFish
{
    public SomaliCavefish(EntityType<? extends SomaliCavefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SOMALI_CAVEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.somali_cavefish.";
    }
}
