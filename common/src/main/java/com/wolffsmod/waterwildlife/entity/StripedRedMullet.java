package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Striped red mullet, Streifenbarbe, rouget de roche. Feels for food in the sand with its barbels. */
public class StripedRedMullet extends WildFish
{
    public StripedRedMullet(EntityType<? extends StripedRedMullet> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.STRIPED_RED_MULLET;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.striped_red_mullet.";
    }
}
