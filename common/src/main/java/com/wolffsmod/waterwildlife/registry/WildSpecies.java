package com.wolffsmod.waterwildlife.registry;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.ecology.Habitat;
import com.wolffsmod.waterwildlife.ecology.Inhabitant;
import com.wolffsmod.waterwildlife.entity.WildFish;

import net.minecraft.world.entity.EntityType;

import java.util.function.Supplier;

/** A species that settles in waters by itself. */
public record WildSpecies(String id, Supplier<? extends EntityType<? extends WildFish>> type, FishBiology biology, Habitat habitat) implements Inhabitant
{}
