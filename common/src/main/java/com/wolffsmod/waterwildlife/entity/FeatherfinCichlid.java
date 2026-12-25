package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Featherfin cichlid, Fadenmaulbrüter, cichlidé plume. Males build craters of sand to dance over. */
public class FeatherfinCichlid extends WildFish
{
    public FeatherfinCichlid(EntityType<? extends FeatherfinCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FEATHERFIN_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.featherfin_cichlid.";
    }
}
