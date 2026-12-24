package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Golden grey mullet, Goldmeeräsche, mulet doré. A slim mullet with a golden spot on its cheek. */
public class GoldenGreyMullet extends WildFish
{
    public GoldenGreyMullet(EntityType<? extends GoldenGreyMullet> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GOLDEN_GREY_MULLET;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.golden_grey_mullet.";
    }
}
