package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Two-banded seabream, Zweibindenbrasse, sar à tête noire. Searches rocky Mediterranean coasts for food. */
public class TwoBandedSeabream extends WildFish
{
    public TwoBandedSeabream(EntityType<? extends TwoBandedSeabream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TWO_BANDED_SEABREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.two_banded_seabream.";
    }
}
