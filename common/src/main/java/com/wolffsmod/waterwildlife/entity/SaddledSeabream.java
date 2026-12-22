package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Saddled seabream, Brandbrasse, oblade. Large shoals in open water along Mediterranean coasts. */
public class SaddledSeabream extends WildFish
{
    public SaddledSeabream(EntityType<? extends SaddledSeabream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SADDLED_SEABREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.saddled_seabream.";
    }
}
