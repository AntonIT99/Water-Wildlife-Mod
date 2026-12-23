package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blackfin icefish, Scotiasee-Eisfisch, grande-gueule antarctique. Its blood has no haemoglobin and is nearly clear. */
public class BlackfinIcefish extends WildFish
{
    public BlackfinIcefish(EntityType<? extends BlackfinIcefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACKFIN_ICEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blackfin_icefish.";
    }
}
