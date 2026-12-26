package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Green Swordtail, Schwertträger, Porte-épée. */
public class GreenSwordtail extends WildFish
{
    public GreenSwordtail(EntityType<? extends GreenSwordtail> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREEN_SWORDTAIL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.green_swordtail.";
    }
}
