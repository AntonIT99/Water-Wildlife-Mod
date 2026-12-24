package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Yellow boxfish, Gelbbrauner Kofferfisch, poisson-coffre jaune. A box of bone, bright yellow with black dots when young. */
public class YellowBoxfish extends WildFish
{
    public YellowBoxfish(EntityType<? extends YellowBoxfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.YELLOW_BOXFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.yellow_boxfish.";
    }
}
