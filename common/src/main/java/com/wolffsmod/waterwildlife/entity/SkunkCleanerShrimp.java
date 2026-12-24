package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Skunk cleaner shrimp, Weißband-Putzergarnele, crevette nettoyeuse. Cleans fish, morays included. */
public class SkunkCleanerShrimp extends WildFish
{
    public SkunkCleanerShrimp(EntityType<? extends SkunkCleanerShrimp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SKUNK_CLEANER_SHRIMP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.skunk_cleaner_shrimp.";
    }
}
