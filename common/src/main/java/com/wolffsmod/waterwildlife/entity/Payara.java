package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Payara, Payara, payara. Its two lower fangs fit into holes in its own skull. */
public class Payara extends WildFish
{
    public Payara(EntityType<? extends Payara> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PAYARA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.payara.";
    }
}
