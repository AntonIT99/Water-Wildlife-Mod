package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic tarpon, Atlantischer Tarpun, tarpon de l'Atlantique. A silver giant that gulps air at the surface. */
public class AtlanticTarpon extends WildFish
{
    public AtlanticTarpon(EntityType<? extends AtlanticTarpon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_TARPON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_tarpon.";
    }
}
