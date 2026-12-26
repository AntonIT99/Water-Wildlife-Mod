package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Roman Seabream, Roman-Meerbrasse, Spare à selle blanche. */
public class RomanSeabream extends WildFish
{
    public RomanSeabream(EntityType<? extends RomanSeabream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ROMAN_SEABREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.roman_seabream.";
    }
}
